import os
import re
import subprocess
import tempfile
import time
import wave
from typing import Callable, Dict, Optional

import numpy as np
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright

from align_and_mux import find_ffmpeg, parse_flylog


PRESET_AUDIO_STUDIO = {
    "tinywhoop": "65–75 mm",
    "cinewhoop": "2–3.5 in",
    "freestyle": "5 in",
}

PRESET_AUDIO_STUDIO_FALLBACK = {
    "tinywhoop": "65-75",
    "cinewhoop": "2-3.5",
    "freestyle": "5 in",
}

PRESET_FPVSOUND_INDEX = {
    "freestyle": 0,   # 4-5 inch
    "cinewhoop": 1,   # 2-3.5 inch
    "tinywhoop": 2,   # <2 inch
}


def _launch_system_browser(playwright):
    last_err = None
    for ch in ("msedge", "chrome"):
        try:
            return playwright.chromium.launch(channel=ch, headless=True)
        except Exception as e:
            last_err = e
    raise RuntimeError(f"无法启动本机 Edge 或 Chrome 浏览器（请确认已安装 Edge 或 Chrome）: {last_err}")


def _check_anti_bot(page, site_name: str):
    try:
        html_low = page.content().lower()
    except Exception:
        return
    markers = ["cf-challenge", "challenges.cloudflare.com", "g-recaptcha", "h-captcha", "verify you are human"]
    if any(m in html_low for m in markers):
        raise RuntimeError(
            f"{site_name} 当前触发了人机验证/安全校验，已按规范自动中止，请手动打开网页下载 WAV 后切到「手动 WAV」模式继续合并。"
        )


def _validate_wav(wav_path: str, min_dur_s: float = 0.5, label: str = "WAV") -> Dict:
    """Verify downloaded WAV is readable, non-empty, meets minimum duration, and is not silent."""
    if not os.path.isfile(wav_path) or os.path.getsize(wav_path) < 44:
        raise RuntimeError(f"{label} 文件为空或损坏，下载可能未完成")
    try:
        with wave.open(wav_path, "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            nf = wf.getnframes()
            raw = wf.readframes(nf)
    except Exception as e:
        raise RuntimeError(f"{label} 无法作为有效 WAV 解析（疑似网站返回错误页）: {e}")

    if sr <= 0 or nf <= 0 or ch <= 0:
        raise RuntimeError(f"{label} 音频帧数为 0，下载无效")
    dur_s = nf / float(sr)
    if dur_s < min_dur_s:
        raise RuntimeError(
            f"{label} 时长过短（仅 {dur_s:.2f}s，期望 ≥ {min_dur_s:.2f}s），疑似合成未完整，请重试或改用「手动 WAV」模式"
        )

    peak = 0
    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16)
        peak = int(np.max(np.abs(arr.astype(np.int32)))) if len(arr) else 0
    elif sw == 1:
        arr = np.frombuffer(raw, dtype=np.uint8).astype(np.int32) - 128
        peak = int(np.max(np.abs(arr))) * 256 if len(arr) else 0
    elif sw == 3:
        # 24-bit little-endian PCM -> scale down to 16-bit equivalent for threshold check
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        hi = (b[:, 2].astype(np.int8).astype(np.int32) << 8) | b[:, 1].astype(np.int32)
        peak = int(np.max(np.abs(hi))) if len(hi) else 0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32)
        peak = int(np.max(np.abs(arr.astype(np.int64))) >> 16) if len(arr) else 0

    if peak <= 64:
        raise RuntimeError(
            f"{label} 检测为全静音（峰值={peak} ≤ 64），疑似网页参数异常或改版，请改用「手动 WAV」模式"
        )

    return {"duration_s": dur_s, "peak": peak, "channels": ch, "sample_rate": sr}


def _locate_fpvsound_offset_input(page):
    """
    Locate FPVSound Sound Offset input reliably by label or containing block text.
    Note: fpvsound.com places '声音偏移（秒）' / 'Sound Offset' inside the direct parent div rather than <label for>.
    """
    by_lbl = page.get_by_label(re.compile(r"Sound\s*Offset|声音偏移", re.I)).first
    if by_lbl.count() > 0:
        return by_lbl

    # Check every number input's direct parent text (or grandparent if parent wraps only the input)
    nums = page.locator("input[type='number']")
    n_cnt = nums.count()
    pattern = re.compile(r"声音偏移|sound\s*offset", re.I)
    for i in range(n_cnt):
        cand = nums.nth(i)
        try:
            parent_txt = cand.evaluate(
                "el => (el.parentElement ? el.parentElement.innerText : '') || ''"
            )
            if pattern.search(parent_txt or ""):
                return cand
        except Exception:
            continue
    return None


def _locate_fpvsound_preset_select(page):
    """Locate FPVSound drone size <select> reliably (avoid matching the zh/en language <select>)."""
    selects = page.locator("select")
    n_cnt = selects.count()
    pattern = re.compile(r"穿越机尺寸|drone\s*size|inch|英寸", re.I)
    for i in range(n_cnt):
        cand = selects.nth(i)
        try:
            txt = cand.evaluate(
                "el => ((el.parentElement ? el.parentElement.innerText : '') + ' ' + el.innerText)"
            )
            if pattern.search(txt or ""):
                return cand
        except Exception:
            continue
    return None


def fetch_audio_studio_wav(
    bbl_path: str,
    out_wav_path: str,
    preset: str = "cinewhoop",
    log_cb: Optional[Callable[[str], None]] = None,
) -> str:
    """Headless fetch of lossless WAV from https://fpvlaptimer.com/audio-studio using Betaflight .bbl/.bfl."""
    def emit(msg: str):
        if log_cb:
            log_cb(msg)

    if not os.path.isfile(bbl_path):
        raise RuntimeError(f"黑匣子文件不存在: {bbl_path}")
    if os.path.getsize(bbl_path) > 10_000_000:
        raise RuntimeError("该黑匣子文件超过 Audio Studio 单文件 10 MB 限制")

    label_match = PRESET_AUDIO_STUDIO.get(preset, "2–3.5 in")
    fallback_match = PRESET_AUDIO_STUDIO_FALLBACK.get(preset, "2-3.5")
    t0 = time.time()
    emit("正在后台启动无头浏览器访问 Audio Studio...")

    tmp_dl = out_wav_path + ".downloading"
    step = "打开 Audio Studio 页面"
    with sync_playwright() as p:
        browser = _launch_system_browser(p)
        try:
            ctx = browser.new_context(accept_downloads=True)
            page = ctx.new_page()
            try:
                page.goto("https://fpvlaptimer.com/audio-studio", wait_until="domcontentloaded", timeout=45000)
                page.locator("input[type='file']").first.wait_for(state="attached", timeout=30000)
                _check_anti_bot(page, "Audio Studio")

                # Ensure Blackbox tab is active
                step = "切换到 Blackbox 上传页签"
                bb_tab = page.locator("button").filter(has_text="Blackbox").first
                if bb_tab.count() > 0:
                    bb_tab.click()
                    page.wait_for_timeout(200)

                step = "上传黑匣子并等待解码"
                emit(f"正在上传黑匣子 {os.path.basename(bbl_path)} 到 Audio Studio 解析...")
                page.locator("input[type='file']").first.set_input_files(bbl_path)

                # Wait until preset buttons become enabled (decode complete)
                page.wait_for_function(
                    "() => { const b = [...document.querySelectorAll('button')].find(x => x.innerText.includes('2–3.5') || x.innerText.includes('2-3.5')); return b && !b.disabled; }",
                    timeout=60000,
                )
                emit(f"Audio Studio 解码完成 ({time.time()-t0:.1f}s)，选择机型预设: {label_match}")

                step = f"点击机型预设按钮 ({label_match})"
                target_btn = page.locator("button").filter(has_text=label_match).first
                if target_btn.count() == 0 and fallback_match:
                    target_btn = page.locator("button").filter(has_text=fallback_match).first
                if target_btn.count() == 0:
                    raise RuntimeError(f"Audio Studio 页面未找到机型预设按钮（{label_match}），疑似网页改版")
                target_btn.click()

                step = "等待 WAV 下载链接生成"
                dl_link = page.locator("a[download]").first
                dl_link.wait_for(state="visible", timeout=30000)
                page.wait_for_timeout(400)

                step = "下载无损 WAV 文件"
                os.makedirs(os.path.dirname(os.path.abspath(out_wav_path)), exist_ok=True)
                with page.expect_download(timeout=60000) as dl_info:
                    dl_link.click()
                dl = dl_info.value
                dl.save_as(tmp_dl)
            except PlaywrightTimeoutError:
                _check_anti_bot(page, "Audio Studio")
                raise RuntimeError(
                    f"Audio Studio 在「{step}」阶段等待超时（网络波动或网页变动），请重试或改用「手动 WAV」模式"
                )

            wav_info = _validate_wav(tmp_dl, min_dur_s=0.5, label="Audio Studio WAV")
            os.replace(tmp_dl, out_wav_path)

            emit(
                f"Audio Studio 无损 WAV 下载完成 ({os.path.getsize(out_wav_path)/1048576:.2f} MB，"
                f"{wav_info['duration_s']:.1f}s，耗时 {time.time()-t0:.1f}s)"
            )
            return out_wav_path
        finally:
            if os.path.exists(tmp_dl):
                try:
                    os.remove(tmp_dl)
                except OSError:
                    pass
            browser.close()


def fetch_fpvsound_wav(
    log_path: str,
    out_wav_path: str,
    preset: str = "cinewhoop",
    log_cb: Optional[Callable[[str], None]] = None,
) -> str:
    """
    Headless fetch of lossless stereo WAV from https://www.fpvsound.com/ using PA01 flylog.lua .log.
    Generates a tiny (~4KB) H.264 placeholder video matching exact log duration and enforces Sound Offset = 0
    so FPVSound exports the full unshifted audio track starting at log t=0.00s.
    """
    def emit(msg: str):
        if log_cb:
            log_cb(msg)

    if not os.path.isfile(log_path):
        raise RuntimeError(f"遥控器日志文件不存在: {log_path}")

    t_log, _ = parse_flylog(log_path)
    raw_log_dur = float(t_log[-1])
    log_dur = raw_log_dur + 0.05
    preset_idx = PRESET_FPVSOUND_INDEX.get(preset, 1)
    t0 = time.time()

    ffmpeg = find_ffmpeg()
    tmp_dl = out_wav_path + ".downloading"
    with tempfile.TemporaryDirectory(prefix="fpvsound_dummy_") as tmp_dir:
        # Match timestamp stem if possible, tiny 64x64 2fps H.264 video (~4KB)
        stem = os.path.splitext(os.path.basename(log_path))[0].replace("_FLY", "")
        dummy_mp4 = os.path.join(tmp_dir, f"{stem}.mp4")
        ff_res = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"color=c=black:s=64x64:r=2:d={log_dur:.2f}",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-tune",
                "stillimage",
                "-preset",
                "ultrafast",
                dummy_mp4,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if ff_res.returncode != 0 or not os.path.isfile(dummy_mp4):
            raise RuntimeError(f"FFmpeg 生成 FPVSound 占位视频失败: {ff_res.stderr.strip()}")

        emit("正在后台启动无头浏览器访问 FPVSound...")
        step = "打开 FPVSound 页面"
        with sync_playwright() as p:
            browser = _launch_system_browser(p)
            try:
                ctx = browser.new_context(accept_downloads=True)
                page = ctx.new_page()
                try:
                    page.goto("https://www.fpvsound.com/", wait_until="domcontentloaded", timeout=45000)
                    mp4_in = page.locator("input[type='file'][accept*='.mp4']").first
                    log_in = page.locator("input[type='file'][accept*='.log']").first
                    mp4_in.wait_for(state="attached", timeout=30000)
                    log_in.wait_for(state="attached", timeout=30000)
                    # Wait briefly for async JS/WASM hydration without ever failing on long-lived analytics connections
                    try:
                        page.wait_for_load_state("networkidle", timeout=12000)
                    except PlaywrightTimeoutError:
                        pass
                    _check_anti_bot(page, "FPVSound")

                    step = "等待前端就绪并加载占位视频与遥控器 .log"
                    emit(f"正在加载遥控器日志 {os.path.basename(log_path)} ({log_dur:.1f}s)...")
                    prev_ready_js = (
                        "() => { const b = [...document.querySelectorAll('button')].find(x => {"
                        " const t = (x.innerText || '').trim(); return t === '预览' || t === 'Preview';"
                        " }); return !!(b && !b.disabled); }"
                    )
                    deadline = time.time() + 35.0
                    ready = False
                    attempt = 0
                    while time.time() < deadline:
                        if page.evaluate(prev_ready_js):
                            ready = True
                            break
                        has_log_loaded = page.evaluate(
                            "(fn) => document.body && document.body.innerText.includes(fn)",
                            os.path.basename(log_path),
                        )
                        if not has_log_loaded:
                            if attempt > 0:
                                # Clear existing files so Chromium always fires a fresh 'change' event after hydration
                                mp4_in.set_input_files([])
                                log_in.set_input_files([])
                            mp4_in.set_input_files(dummy_mp4)
                            page.wait_for_timeout(400)
                            log_in.set_input_files(log_path)
                            attempt += 1
                        page.wait_for_timeout(1200)
                        if page.evaluate(prev_ready_js):
                            ready = True
                            break
                    if not ready:
                        _check_anti_bot(page, "FPVSound")
                        raise RuntimeError(
                            "FPVSound 在加载视频与日志后预览按钮仍未就绪（疑似前端脚本加载超时或网页改版），请重试或改用「手动 WAV」模式"
                        )

                    # Select drone preset strictly by size selector
                    step = "选择机型尺寸预设"
                    sel = _locate_fpvsound_preset_select(page)
                    if sel is None or not sel.is_visible():
                        raise RuntimeError("FPVSound 页面未找到「穿越机尺寸」下拉框，疑似网页改版")
                    sel.select_option(index=preset_idx)

                    # Strictly locate Sound Offset input, set to 0, and verify readback == 0
                    step = "设置 Sound Offset = 0"
                    offset_in = _locate_fpvsound_offset_input(page)
                    if offset_in is None or not offset_in.is_visible():
                        raise RuntimeError(
                            "FPVSound 页面未找到可见的「声音偏移 / Sound Offset」输入框，已中止以防音画静默错位，请改用「手动 WAV」模式"
                        )
                    offset_in.fill("0")
                    offset_in.dispatch_event("input")
                    offset_in.dispatch_event("change")
                    page.wait_for_timeout(200)
                    readback = offset_in.input_value().strip()
                    try:
                        rb_val = float(readback)
                    except ValueError:
                        rb_val = 999.0
                    if abs(rb_val) > 1e-6:
                        raise RuntimeError(
                            f"FPVSound 声音偏移回读校验失败（期望 0，实际 '{readback}'），已中止以防音画错位"
                        )

                    step = "点击预览触发合成"
                    prev_btn = page.locator("button").filter(has_text=re.compile(r"^\s*(预览|Preview)\s*$")).first
                    if prev_btn.count() == 0 or prev_btn.is_disabled():
                        raise RuntimeError("FPVSound 预览按钮未就绪，请检查 .log 格式或网页是否改版")

                    emit("正在请求 FPVSound 合成引擎生成音效...")
                    prev_btn.click()

                    step = "等待 FPVSound 合成完成"
                    page.wait_for_function(
                        "() => { const b = [...document.querySelectorAll('button')].find(x => { const t = (x.innerText || '').trim(); return t === '仅声音' || t === 'Audio' || t === 'Audio Only'; }); return b && !b.disabled; }",
                        timeout=90000,
                    )
                    emit(f"FPVSound 合成完成 ({time.time()-t0:.1f}s)，正在下载纯音频 WAV...")

                    step = "下载纯音频 WAV"
                    audio_btn = page.locator("button").filter(has_text=re.compile(r"^\s*(仅声音|Audio|Audio Only)\s*$")).first
                    if audio_btn.count() == 0:
                        raise RuntimeError("FPVSound 未找到「仅声音 / Audio」下载按钮，疑似网页改版")

                    os.makedirs(os.path.dirname(os.path.abspath(out_wav_path)), exist_ok=True)
                    with page.expect_download(timeout=90000) as dl_info:
                        audio_btn.click()
                    dl = dl_info.value
                    dl.save_as(tmp_dl)
                except PlaywrightTimeoutError:
                    _check_anti_bot(page, "FPVSound")
                    raise RuntimeError(
                        f"FPVSound 在「{step}」阶段等待超时（网络波动或网页变动），请重试或改用「手动 WAV」模式"
                    )

                min_expected_dur = max(0.5, 0.9 * raw_log_dur)
                wav_info = _validate_wav(tmp_dl, min_dur_s=min_expected_dur, label="FPVSound WAV")
                os.replace(tmp_dl, out_wav_path)

                emit(
                    f"FPVSound 立体声 WAV 下载完成 ({os.path.getsize(out_wav_path)/1048576:.2f} MB，"
                    f"{wav_info['duration_s']:.1f}s，耗时 {time.time()-t0:.1f}s)"
                )
                return out_wav_path
            finally:
                if os.path.exists(tmp_dl):
                    try:
                        os.remove(tmp_dl)
                    except OSError:
                        pass
                browser.close()
