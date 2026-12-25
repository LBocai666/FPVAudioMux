import copy
import datetime
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional
from urllib.parse import parse_qs, urlparse

from align_and_mux import (
    align_bbl_to_o4,
    align_flylog_to_o4,
    find_ffmpeg,
    find_ffprobe,
    find_gyroflow,
    mux_aligned_audio,
    parse_flylog,
    probe_video_info,
)
from audio_synth import (
    find_active_flight_start,
    get_audio_presets_schema,
    parse_flylog_ext,
    synthesize_from_bbl,
    synthesize_from_flylog,
)
from bbl_parser import parse_bbl
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(BASE_DIR, "web")
CACHE_DIR = os.path.join(BASE_DIR, ".cache")
PREVIEW_DIR = os.path.join(CACHE_DIR, "previews")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(PREVIEW_DIR, exist_ok=True)

MAX_STORED_JOBS = 20
MAX_PREVIEW_FILES = 6
FIXED_RESPONSE_COMP_MS = 12.0

JOBS: Dict[str, Dict] = {}
JOBS_LOCK = threading.Lock()
TK_LOCK = threading.Lock()
PIPELINE_LOCK = threading.Lock()
PREVIEW_LOCK = threading.Lock()


def _fmt_exc(e: Exception) -> str:
    msg = str(e).strip()
    if isinstance(e, RuntimeError) and msg:
        return msg
    if msg:
        return f"{type(e).__name__}: {msg}"
    return type(e).__name__


def _pick_dialog(mode: str, title: str = "", filetypes=None):
    """Open native Windows file/folder dialog without uploading huge files to browser."""
    with TK_LOCK:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        root.update()
        try:
            if mode == "folder":
                path = filedialog.askdirectory(title=title or "选择素材文件夹")
                return path or ""
            if mode == "files":
                paths = filedialog.askopenfilenames(
                    title=title or "选择文件（可按住 Ctrl/Shift 多选）",
                    filetypes=filetypes or [("所有文件", "*.*")],
                )
                return list(paths) if paths else []
            path = filedialog.askopenfilename(
                title=title or "选择文件",
                filetypes=filetypes or [("所有文件", "*.*")],
            )
            return path or ""
        finally:
            root.destroy()


def _parse_dji_filename_ts(name: str) -> Optional[float]:
    m = re.search(r"(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})", name)
    if not m:
        return None
    try:
        dt = datetime.datetime(*map(int, m.groups()))
        return dt.timestamp()
    except Exception:
        return None


def _parse_dji_filename_seq(name: str) -> Optional[int]:
    m = re.search(r"DJI_\d{14}_(\d{4})_", name, re.I)
    if not m:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None


def _parse_flylog_filename_ts(name: str) -> Optional[float]:
    # Matches both YYYYMMDD_HHMMSS_FPV.log and legacy YYYYMMDD_HHMMSS_FLY.log
    m = re.search(r"(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})", name)
    if not m:
        return None
    try:
        dt = datetime.datetime(*map(int, m.groups()))
        return dt.timestamp()
    except Exception:
        return None


def _read_bbl_quick_meta(bbl_path: str) -> Dict:
    """Fast scan of BBL header datetime (UTC -> local) and approximate duration via I-frames."""
    size = os.path.getsize(bbl_path)
    meta = {
        "path": bbl_path,
        "name": os.path.basename(bbl_path),
        "size": size,
        "valid": size >= 20480,
        "start_ts": None,
        "duration_s": None,
        "reason": "" if size >= 20480 else "空日志(<20KB，未开启录制开关)",
    }
    if os.path.basename(bbl_path).lower() == "btfl_all.bbl":
        meta["valid"] = False
        meta["reason"] = "跳过合并虚拟视图 btfl_all.bbl"
        return meta

    try:
        with open(bbl_path, "rb") as f:
            head = f.read(16384)
            pos = 0
            while pos < len(head) and head[pos : pos + 2] == b"H ":
                nl = head.find(b"\n", pos)
                if nl == -1:
                    break
                line = head[pos + 2 : nl].decode("ascii", errors="replace")
                if line.startswith("Log start datetime:"):
                    dt_str = line.split(":", 1)[1].strip()
                    try:
                        dt_utc = datetime.datetime.fromisoformat(dt_str.replace("Z", "+00:00"))
                        meta["start_ts"] = dt_utc.astimezone().timestamp()
                    except Exception:
                        pass
                pos = nl + 1

            if meta["valid"]:
                def read_uvb(buf, idx):
                    v = 0
                    sh = 0
                    while idx < len(buf):
                        b = buf[idx]
                        idx += 1
                        v |= (b & 0x7F) << sh
                        if not (b & 0x80):
                            break
                        sh += 7
                    return v, idx

                first_i = head.find(b"I", pos)
                t_first = None
                li_first = None
                if first_i != -1:
                    li_first, p2 = read_uvb(head, first_i + 1)
                    t_first, _ = read_uvb(head, p2)

                f.seek(max(pos, size - 8192))
                tail = f.read()
                if t_first is not None:
                    best_t = None
                    for j in range(len(tail) - 10, -1, -1):
                        if tail[j] == ord("I"):
                            li2, k2 = read_uvb(tail, j + 1)
                            t2, _ = read_uvb(tail, k2)
                            if li2 > li_first + 64 and t2 > t_first + 100000:
                                ratio = (t2 - t_first) / float(li2 - li_first)
                                if 80.0 <= ratio <= 600.0:
                                    best_t = (t2 - t_first) / 1e6
                                    break
                    if best_t is not None and 0.5 <= best_t <= 3600.0:
                        meta["duration_s"] = round(best_t, 2)
    except Exception:
        pass

    if meta["start_ts"] is None:
        meta["start_ts"] = os.path.getmtime(bbl_path)
    return meta


def _read_flylog_quick_meta(log_path: str) -> Dict:
    size = os.path.getsize(log_path)
    meta = {
        "path": log_path,
        "name": os.path.basename(log_path),
        "size": size,
        "valid": False,
        "start_ts": _parse_flylog_filename_ts(os.path.basename(log_path)) or os.path.getmtime(log_path),
        "duration_s": None,
        "reason": "",
    }
    try:
        t_arr, _ = parse_flylog(log_path)
        meta["duration_s"] = round(float(t_arr[-1]), 2)
        meta["valid"] = meta["duration_s"] >= 1.0
        if not meta["valid"]:
            meta["reason"] = "飞行时长过短(<1s)"
    except Exception as e:
        meta["reason"] = _fmt_exc(e)
    return meta


def _is_dji_split_continuation(prev_v: Dict, curr_v: Dict) -> bool:
    if prev_v.get("has_audio") or curr_v.get("has_audio"):
        return False
    if (
        prev_v.get("width") != curr_v.get("width")
        or prev_v.get("height") != curr_v.get("height")
        or prev_v.get("codec") != curr_v.get("codec")
    ):
        return False
    if abs(float(prev_v.get("fps", 0)) - float(curr_v.get("fps", 0))) > 0.15:
        return False
    if int(prev_v.get("size", 0)) < 3_000_000_000:
        return False
    seq_prev = _parse_dji_filename_seq(prev_v["name"])
    seq_curr = _parse_dji_filename_seq(curr_v["name"])
    if seq_prev is not None and seq_curr is not None and seq_curr != seq_prev + 1:
        return False
    ts_prev = _parse_dji_filename_ts(prev_v["name"])
    ts_curr = _parse_dji_filename_ts(curr_v["name"])
    if ts_prev is None or ts_curr is None:
        return False
    expected_next = ts_prev + float(prev_v.get("duration_s", 0.0))
    gap = ts_curr - expected_next
    return -5.0 <= gap <= 10.0


def _build_video_group_entry(segs: List[Dict]) -> Dict:
    if len(segs) == 1:
        v = dict(segs[0])
        v["paths"] = [v["path"]]
        v["segments"] = [dict(segs[0])]
        v["is_merged"] = False
        return v

    first = segs[0]
    tail_tags = []
    for s in segs[1:]:
        seq = _parse_dji_filename_seq(s["name"])
        tail_tags.append(f"_{seq:04d}" if seq is not None else s["name"])
    stem0 = os.path.splitext(first["name"])[0]
    display_name = f"{stem0} + {' + '.join(tail_tags)} ({len(segs)}段合并)"
    return {
        "path": first["path"],
        "paths": [s["path"] for s in segs],
        "segments": [dict(s) for s in segs],
        "is_merged": True,
        "name": display_name,
        "size": sum(int(s["size"]) for s in segs),
        "duration_s": round(sum(float(s["duration_s"]) for s in segs), 3),
        "width": first["width"],
        "height": first["height"],
        "codec": first["codec"],
        "fps": first["fps"],
        "has_djmd": all(s.get("has_djmd") for s in segs),
        "has_audio": any(s.get("has_audio") for s in segs),
        "start_ts": first["start_ts"],
    }


def _group_split_dji_videos(raw_videos: List[Dict]) -> List[Dict]:
    if not raw_videos:
        return []
    ordered = sorted(
        raw_videos,
        key=lambda v: (
            _parse_dji_filename_ts(v["name"]) or v.get("start_ts") or 0.0,
            _parse_dji_filename_seq(v["name"]) or 0,
            v["name"].lower(),
        ),
    )
    groups: List[List[Dict]] = []
    for v in ordered:
        if groups and _is_dji_split_continuation(groups[-1][-1], v):
            groups[-1].append(v)
        else:
            groups.append([v])
    return [_build_video_group_entry(g) for g in groups]


def scan_folder_and_pair(folder: str) -> Dict:
    """Scan a flight footage folder, auto-group DJI 4GB splits, and auto-pair with BBL / EdgeTX .log."""
    if not os.path.isdir(folder):
        raise RuntimeError(f"文件夹不存在: {folder}")

    raw_videos = []
    skipped_videos = []
    bbls = []
    skipped_bbls = []
    logs = []
    skipped_logs = []

    for entry in sorted(os.scandir(folder), key=lambda e: e.name.lower()):
        if not entry.is_file():
            continue
        ext = os.path.splitext(entry.name)[1].lower()
        low_name = entry.name.lower()
        if ext in (".mp4", ".mov"):
            if low_name.endswith(("_audio.mp4", "_bbl_audio.mp4", "_log_audio.mp4", "_wav_audio.mp4")):
                skipped_videos.append({"name": entry.name, "reason": "已合成的带声文件"})
                continue
            try:
                vi = probe_video_info(entry.path)
                if not vi["has_djmd"]:
                    skipped_videos.append({"name": entry.name, "reason": "无 DJI djmd 陀螺仪轨（如眼镜录屏）"})
                    continue
                if vi["has_audio"]:
                    skipped_videos.append({"name": entry.name, "reason": "已包含音轨（非天空端无声原片）"})
                    continue
                vi["start_ts"] = _parse_dji_filename_ts(entry.name) or os.path.getmtime(entry.path)
                raw_videos.append(vi)
            except Exception as e:
                skipped_videos.append({"name": entry.name, "reason": f"探测失败: {_fmt_exc(e)}"})
        elif ext in (".bbl", ".bfl"):
            bm = _read_bbl_quick_meta(entry.path)
            if bm["valid"]:
                bbls.append(bm)
            else:
                skipped_bbls.append({"name": entry.name, "size": bm["size"], "reason": bm["reason"]})
        elif ext == ".log":
            lm = _read_flylog_quick_meta(entry.path)
            if lm["valid"]:
                logs.append(lm)
            else:
                skipped_logs.append({"name": entry.name, "size": lm["size"], "reason": lm["reason"]})

    videos = _group_split_dji_videos(raw_videos)

    def pair_globally(candidates, max_dur_diff=25.0):
        scored = []
        for vi_idx, v in enumerate(videos):
            for c in candidates:
                cdur = c.get("duration_s")
                ts_diff = abs((c.get("start_ts") or 0.0) - (v.get("start_ts") or 0.0))
                if cdur is None:
                    if ts_diff > 120.0:
                        continue
                    dur_diff = 999.0
                else:
                    dur_diff = abs(cdur - v["duration_s"])
                    if dur_diff > max_dur_diff:
                        if not (cdur < v["duration_s"] and ts_diff <= 90.0):
                            continue
                score = dur_diff * 12.0 + min(ts_diff, 3600.0) * 0.05
                scored.append((score, vi_idx, c, dur_diff, ts_diff))
        scored.sort(key=lambda x: x[0])
        assigned = {}
        used_c = set()
        for score, vi_idx, c, dur_diff, ts_diff in scored:
            if vi_idx in assigned or c["path"] in used_c:
                continue
            assigned[vi_idx] = (c, dur_diff, ts_diff)
            used_c.add(c["path"])
        return assigned

    bbl_map = pair_globally(bbls, max_dur_diff=20.0)
    log_map = pair_globally(logs, max_dur_diff=20.0)

    pairs = []
    for vi_idx, v in enumerate(videos):
        b_hit = bbl_map.get(vi_idx)
        l_hit = log_map.get(vi_idx)

        note_parts = []
        if v.get("is_merged"):
            note_parts.append(f"自动合并 {len(v['segments'])} 段")
        if b_hit:
            if b_hit[1] >= 999.0:
                note_parts.append("BBL 时长未知(按时间接近待核对)")
            else:
                note_parts.append(f"BBL 时长差 {b_hit[1]:.2f}s")
        if l_hit:
            if l_hit[1] >= 999.0:
                note_parts.append("LOG 时长未知(待核对)")
            else:
                note_parts.append(f"LOG 时长差 {l_hit[1]:.2f}s")

        b_confident = bool(b_hit and b_hit[1] < 999.0)
        l_confident = bool(l_hit and l_hit[1] < 999.0)
        default_checked = b_confident or l_confident
        pairs.append(
            {
                "video": v,
                "bbl": b_hit[0] if b_hit else None,
                "log": l_hit[0] if l_hit else None,
                "checked": default_checked,
                "note": " · ".join(note_parts) if note_parts else "未匹配到有效日志",
            }
        )

    return {
        "folder": folder,
        "pairs": pairs,
        "all_videos": videos,
        "all_bbls": bbls,
        "all_logs": logs,
        "skipped": {
            "videos": skipped_videos,
            "bbls": skipped_bbls,
            "logs": skipped_logs,
        },
    }


def _update_job(job_id: str, **kwargs):
    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id].update(kwargs)


def _append_log(job_id: str, msg: str):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id]["logs"].append(f"[{ts}] {msg}")


def _prune_old_jobs_locked():
    if len(JOBS) <= MAX_STORED_JOBS:
        return
    removable = [jid for jid, j in JOBS.items() if j.get("status") != "running"]
    excess = len(JOBS) - MAX_STORED_JOBS
    for jid in removable[:excess]:
        JOBS.pop(jid, None)


def _prune_old_previews():
    try:
        files = []
        for e in os.scandir(PREVIEW_DIR):
            if e.is_file() and e.name.endswith(".wav"):
                files.append((e.stat().st_mtime, e.path))
        files.sort(reverse=True)
        for _, p in files[MAX_PREVIEW_FILES:]:
            try:
                os.remove(p)
            except OSError:
                pass
    except OSError:
        pass


def _extract_item_mp4_paths(item: Dict) -> List[str]:
    raw_list = item.get("mp4_paths")
    if isinstance(raw_list, list) and raw_list:
        paths = [str(p).strip() for p in raw_list if str(p).strip()]
    else:
        single = (item.get("mp4_path") or "").strip()
        paths = [single] if single else []
    seen = set()
    unique = []
    for p in paths:
        k = os.path.abspath(p).lower()
        if k not in seen:
            seen.add(k)
            unique.append(p)
    if len(unique) > 1:
        parsed_ts = [_parse_dji_filename_ts(os.path.basename(p)) for p in unique]
        if all(ts is not None for ts in parsed_ts):
            unique.sort(
                key=lambda p: (
                    _parse_dji_filename_ts(os.path.basename(p)) or 0.0,
                    _parse_dji_filename_seq(os.path.basename(p)) or 0,
                    os.path.basename(p).lower(),
                )
            )
    return unique


def _validate_source_videos(mp4_paths: List[str], item_idx: int) -> None:
    if not mp4_paths:
        raise RuntimeError(f"第 {item_idx + 1} 项未指定视频文件")
    for p in mp4_paths:
        if not os.path.isfile(p):
            raise RuntimeError(f"第 {item_idx + 1} 项视频文件不存在: {p}")
        vi = probe_video_info(p)
        if vi.get("has_audio"):
            raise RuntimeError(
                f"源视频已含音轨，请使用大疆天空端无声原片（勿重复选择已合成文件）: {os.path.basename(p)}"
            )


def _generate_preview_audio(body: Dict) -> Dict:
    """Render a local 48 kHz Stereo preview WAV into .cache/previews/ for instant browser playback."""
    mode = (body.get("mode") or "bbl").strip().lower()
    preset = (body.get("preset") or "cinewhoop").strip().lower()
    style = (body.get("style") or "cinematic").strip().lower()
    tuning = body.get("tuning") if isinstance(body.get("tuning"), dict) else None
    full_render = bool(body.get("full", False))

    raw_clip = body.get("clip_duration_s", body.get("max_duration_s", 20.0))
    try:
        clip_dur = max(4.0, min(120.0, float(raw_clip if raw_clip is not None else 20.0)))
    except (TypeError, ValueError):
        clip_dur = 20.0

    raw_start = body.get("start_s", None)
    req_start: Optional[float] = None
    if raw_start is not None and str(raw_start).strip() != "":
        try:
            req_start = max(0.0, float(raw_start))
        except (TypeError, ValueError):
            req_start = None

    bbl_path = (body.get("bbl_path") or "").strip()
    log_path = (body.get("log_path") or "").strip()
    mp4_paths = _extract_item_mp4_paths(body)

    # Decide which source to preview
    use_kind = mode
    if mode == "both":
        if bbl_path and os.path.isfile(bbl_path):
            use_kind = "bbl"
        elif log_path and os.path.isfile(log_path):
            use_kind = "log"
        else:
            raise RuntimeError("请先选择有效的 .bbl 黑匣子或遥控器 .log 日志后再试听")

    token = uuid.uuid4().hex[:14]
    out_wav = os.path.join(PREVIEW_DIR, f"preview_{token}.wav")
    auto_start = False

    if use_kind == "bbl":
        if not bbl_path or not os.path.isfile(bbl_path):
            raise RuntimeError("请先选择有效的 .bbl 黑匣子文件")
        bbl_data = parse_bbl(bbl_path)
        full_dur = float(bbl_data.duration_s)
        if full_render:
            eff_start = 0.0
            eff_clip = None
        else:
            if req_start is None:
                eff_start = find_active_flight_start(bbl_data.t_s, np.mean(bbl_data.motor_norm, axis=1), clip_dur)
                auto_start = True
            else:
                eff_start = min(req_start, max(0.0, full_dur - 1.0))
            eff_clip = clip_dur
        res = synthesize_from_bbl(
            bbl_path,
            out_wav,
            preset=preset,
            style=style,
            tuning=tuning,
            bbl_data=bbl_data,
            start_s=eff_start,
            clip_duration_s=eff_clip,
        )
    elif use_kind == "log":
        if not log_path or not os.path.isfile(log_path):
            raise RuntimeError("请先选择有效的遥控器 .log 日志文件")
        parsed_log = parse_flylog_ext(log_path)
        t_log = parsed_log["t_s"]
        full_dur = float(t_log[-1])
        if full_render:
            eff_start = 0.0
            eff_clip = None
        else:
            if req_start is None:
                thr_01 = np.clip((parsed_log["sticks"][:, 0] + 1024.0) / 2048.0, 0.0, 1.0)
                eff_start = find_active_flight_start(t_log, thr_01, clip_dur)
                auto_start = True
            else:
                eff_start = min(req_start, max(0.0, full_dur - 1.0))
            eff_clip = clip_dur

        # Try O4 2000Hz gyro fusion automatically when a valid DJI O4 MP4 is also selected
        o4_fusion = None
        valid_mp4s = [p for p in mp4_paths if os.path.isfile(p)]
        if valid_mp4s:
            try:
                al = align_flylog_to_o4(
                    valid_mp4s,
                    log_path,
                    CACHE_DIR,
                    response_comp_ms=FIXED_RESPONSE_COMP_MS,
                    return_o4_omega=True,
                )
                t_o4, w_o4 = al.pop("_o4_omega")
                R_o4 = al.pop("_R_o4_to_body", None)
                o4_fusion = {
                    "t_o4": t_o4,
                    "w_o4": w_o4,
                    "offset_s": al["offset_s"],
                    "R_o4_to_body": R_o4,
                    "rot_confidence": al.get("rot_confidence", 0.0),
                }
            except Exception:
                o4_fusion = None

        res = synthesize_from_flylog(
            log_path,
            out_wav,
            preset=preset,
            style=style,
            tuning=tuning,
            o4_fusion=o4_fusion,
            start_s=eff_start,
            clip_duration_s=eff_clip,
            parsed_log=parsed_log,
        )
    else:
        raise RuntimeError(f"不支持的试听路线: {mode}")

    _prune_old_previews()
    actual_start = round(float(eff_start), 2)
    actual_end = round(min(full_dur, actual_start + float(res["duration_s"])), 2)
    return {
        "token": token,
        "audio_url": f"/api/preview-audio?token={token}",
        "source_kind": use_kind,
        "start_s": actual_start,
        "end_s": actual_end,
        "auto_start": auto_start,
        "duration_s": res["duration_s"],
        "full_duration_s": round(full_dur, 2),
        "is_partial": bool((not full_render) and (full_dur > res["duration_s"] + 0.25)),
        "render_ms": res["render_ms"],
        "sample_rate": res["sample_rate"],
        "channels": res["channels"],
        "o4_fused": res["o4_fused"],
        "metrics": res["metrics"],
    }


def _run_pipeline_worker(job_id: str, payload: Dict):
    items = payload.get("items", [])
    preset = (payload.get("preset") or "cinewhoop").strip().lower()
    style = (payload.get("style") or "cinematic").strip().lower()
    tuning = payload.get("tuning") if isinstance(payload.get("tuning"), dict) else None
    mode = (payload.get("mode") or "bbl").strip().lower()  # bbl | log | both

    results = []
    failed = []
    total = len(items)
    try:
        if total == 0:
            raise RuntimeError("未提交任何待处理素材")
        if mode not in ("bbl", "log", "both"):
            raise RuntimeError(f"不支持的处理路线: {mode}")

        for idx, item in enumerate(items):
            mp4_paths = _extract_item_mp4_paths(item)
            bbl_path = (item.get("bbl_path") or "").strip()
            log_path = (item.get("log_path") or "").strip()

            display_name = (
                f"{os.path.basename(mp4_paths[0])} (+{len(mp4_paths)-1}段合并)"
                if len(mp4_paths) > 1
                else (os.path.basename(mp4_paths[0]) if mp4_paths else f"第 {idx+1} 项")
            )

            try:
                _validate_source_videos(mp4_paths, idx)
            except Exception as e:
                err_msg = _fmt_exc(e)
                _append_log(job_id, f"[跳过] ({idx+1}/{total}) {display_name}: {err_msg}")
                failed.append({"item": display_name, "mode": mode, "error": err_msg})
                continue

            primary_mp4 = mp4_paths[0]
            base_dir = os.path.dirname(os.path.abspath(primary_mp4))
            out_video_dir = os.path.join(base_dir, "output_video")
            os.makedirs(out_video_dir, exist_ok=True)
            stem = os.path.splitext(os.path.basename(primary_mp4))[0]
            if len(mp4_paths) > 1:
                stem = f"{stem}_merged"

            sub_modes = []
            if mode == "both":
                if bbl_path:
                    sub_modes.append("bbl")
                if log_path:
                    sub_modes.append("log")
                if not sub_modes:
                    err_msg = f"{display_name} 未提供 .bbl 或 .log 文件"
                    _append_log(job_id, f"[跳过] ({idx+1}/{total}) {err_msg}")
                    failed.append({"item": display_name, "mode": "both", "error": err_msg})
                    continue
            else:
                sub_modes.append(mode)

            for sm_i, sm in enumerate(sub_modes):
                base_pct = (idx + sm_i / max(1, len(sub_modes))) / max(1, total)
                span_pct = (1.0 / max(1, len(sub_modes))) / max(1, total)
                _update_job(
                    job_id,
                    current_item=f"({idx+1}/{total}) {display_name} [{sm.upper()}]",
                    progress=round(base_pct * 100, 1),
                )
                _append_log(job_id, f"=== 开始处理 ({idx+1}/{total}): {display_name} [模式: {sm} | 本地物理引擎] ===")
                if len(mp4_paths) > 1:
                    seg_list = " + ".join(os.path.basename(p) for p in mp4_paths)
                    _append_log(job_id, f"多段大疆原片直出合并序列: {seg_list}")

                def log_cb(m):
                    _append_log(job_id, m)

                try:
                    with tempfile.TemporaryDirectory(prefix="fpv_synth_") as tmp_dir:
                        if sm == "bbl":
                            if not bbl_path or not os.path.isfile(bbl_path):
                                raise RuntimeError(f"缺少有效的 .bbl 黑匣子文件: {display_name}")
                            out_mp4 = os.path.join(out_video_dir, f"{stem}_bbl_audio.mp4")
                            tmp_wav = os.path.join(tmp_dir, f"{stem}_bbl.wav")

                            # 1) Decode BBL once & align 3D gyro
                            bbl_data = parse_bbl(bbl_path)
                            align_info = align_bbl_to_o4(
                                mp4_paths, bbl_path, CACHE_DIR, bbl_data=bbl_data, log_cb=log_cb
                            )
                            _update_job(job_id, progress=round((base_pct + span_pct * 0.25) * 100, 1))

                            # 2) Synthesize 48 kHz Stereo WAV locally in temp dir (no output_audio/)
                            synth_info = synthesize_from_bbl(
                                bbl_path,
                                tmp_wav,
                                preset=preset,
                                style=style,
                                tuning=tuning,
                                bbl_data=bbl_data,
                                log_cb=log_cb,
                            )
                            _update_job(job_id, progress=round((base_pct + span_pct * 0.60) * 100, 1))

                            # 3) Bit-exact MP4 box-level ALAC injection
                            mux_res = mux_aligned_audio(
                                mp4_paths,
                                tmp_wav,
                                out_mp4,
                                align_info["offset_s"],
                                log_cb=log_cb,
                                progress_cb=lambda p: _update_job(
                                    job_id, progress=round((base_pct + span_pct * (0.60 + 0.40 * p)) * 100, 1)
                                ),
                            )
                            results.append(
                                {
                                    "source_video": primary_mp4,
                                    "source_videos": mp4_paths,
                                    "segment_count": len(mp4_paths),
                                    "mode": "bbl",
                                    "output_mp4": out_mp4,
                                    "align": align_info,
                                    "synth": {
                                        "preset": preset,
                                        "style": style,
                                        "o4_fused": False,
                                        "render_ms": synth_info["render_ms"],
                                        "metrics": synth_info["metrics"],
                                    },
                                    "output_size_mb": round(mux_res["output_size"] / 1048576.0, 1),
                                }
                            )

                        elif sm == "log":
                            if not log_path or not os.path.isfile(log_path):
                                raise RuntimeError(f"缺少有效的遥控器 .log 文件: {display_name}")
                            out_mp4 = os.path.join(out_video_dir, f"{stem}_log_audio.mp4")
                            tmp_wav = os.path.join(tmp_dir, f"{stem}_log.wav")

                            # 1) Align stick-to-gyro first & extract O4 2000Hz gyro for cross-source fusion
                            align_info = align_flylog_to_o4(
                                mp4_paths,
                                log_path,
                                CACHE_DIR,
                                response_comp_ms=FIXED_RESPONSE_COMP_MS,
                                return_o4_omega=True,
                                log_cb=log_cb,
                            )
                            t_o4, w_o4 = align_info.pop("_o4_omega")
                            R_o4 = align_info.pop("_R_o4_to_body", None)
                            o4_fusion = {
                                "t_o4": t_o4,
                                "w_o4": w_o4,
                                "offset_s": align_info["offset_s"],
                                "R_o4_to_body": R_o4,
                                "rot_confidence": align_info.get("rot_confidence", 0.0),
                            }
                            _update_job(job_id, progress=round((base_pct + span_pct * 0.25) * 100, 1))

                            # 2) Synthesize 48 kHz Stereo WAV locally with O4 2000Hz gyro fusion
                            synth_info = synthesize_from_flylog(
                                log_path,
                                tmp_wav,
                                preset=preset,
                                style=style,
                                tuning=tuning,
                                o4_fusion=o4_fusion,
                                log_cb=log_cb,
                            )
                            _update_job(job_id, progress=round((base_pct + span_pct * 0.60) * 100, 1))

                            # 3) Bit-exact MP4 box-level ALAC injection
                            mux_res = mux_aligned_audio(
                                mp4_paths,
                                tmp_wav,
                                out_mp4,
                                align_info["offset_s"],
                                log_cb=log_cb,
                                progress_cb=lambda p: _update_job(
                                    job_id, progress=round((base_pct + span_pct * (0.60 + 0.40 * p)) * 100, 1)
                                ),
                            )
                            results.append(
                                {
                                    "source_video": primary_mp4,
                                    "source_videos": mp4_paths,
                                    "segment_count": len(mp4_paths),
                                    "mode": "log",
                                    "output_mp4": out_mp4,
                                    "align": align_info,
                                    "synth": {
                                        "preset": preset,
                                        "style": style,
                                        "o4_fused": synth_info["o4_fused"],
                                        "render_ms": synth_info["render_ms"],
                                        "metrics": synth_info["metrics"],
                                    },
                                    "output_size_mb": round(mux_res["output_size"] / 1048576.0, 1),
                                }
                            )
                except Exception as e:
                    err_msg = _fmt_exc(e)
                    _append_log(job_id, f"[失败] {display_name} [{sm.upper()}]: {err_msg}")
                    failed.append({"item": display_name, "mode": sm, "error": err_msg})

        if not failed:
            _update_job(
                job_id,
                status="done",
                progress=100.0,
                current_item="全部处理完成",
                results=results,
                failed=[],
            )
            _append_log(job_id, f"全部任务完成，共生成 {len(results)} 个 48kHz 立体声无损带声母版文件。")
        else:
            summary = "；".join(f"{f['item']} [{f['mode'].upper()}]: {f['error']}" for f in failed[:4])
            if len(failed) > 4:
                summary += f"；其余 {len(failed) - 4} 项请查看执行日志"
            err_headline = f"{len(failed)} 项失败（成功 {len(results)} 项）: {summary}"
            _append_log(job_id, f"任务结束：{err_headline}")
            _update_job(
                job_id,
                status="error",
                progress=100.0,
                current_item=f"完成 {len(results)} 项，失败 {len(failed)} 项",
                error=err_headline,
                results=results,
                failed=failed,
            )
    except Exception as e:
        err_msg = _fmt_exc(e)
        _append_log(job_id, f"错误: {err_msg}")
        _update_job(job_id, status="error", error=err_msg, results=results, failed=failed)
    finally:
        PIPELINE_LOCK.release()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send_json(self, obj, status=200):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_wav_with_range(self, wav_path: str):
        file_size = os.path.getsize(wav_path)
        range_hdr = self.headers.get("Range")
        start = 0
        end = file_size - 1
        status = 200
        if range_hdr and range_hdr.startswith("bytes="):
            spec = range_hdr[6:].split(",", 1)[0].strip()
            if "-" in spec:
                s_part, e_part = spec.split("-", 1)
                if s_part == "" and e_part:
                    length = int(e_part)
                    start = max(0, file_size - length)
                    end = file_size - 1
                else:
                    start = int(s_part) if s_part else 0
                    end = int(e_part) if e_part else (file_size - 1)
                if start >= file_size or start > end:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.end_headers()
                    return
                end = min(end, file_size - 1)
                status = 206

        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.send_header("Content-Length", str(length))
        self.end_headers()

        with open(wav_path, "rb") as f:
            f.seek(start)
            rem = length
            while rem > 0:
                chunk = f.read(min(262144, rem))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    break
                rem -= len(chunk)

    def _validate_host(self) -> bool:
        host = (self.headers.get("Host") or "").strip().lower()
        port = self.server.server_port
        allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if host not in allowed:
            self._send_json({"error": f"拒绝非法 Host 请求头: {host}"}, 403)
            return False
        return True

    def _validate_json_content_type(self) -> bool:
        ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ctype != "application/json":
            self._send_json({"error": "POST 接口仅接受 Content-Type: application/json"}, 415)
            return False
        return True

    def _read_json(self) -> Dict:
        cl = int(self.headers.get("Content-Length", "0"))
        if cl <= 0:
            return {}
        return json.loads(self.rfile.read(cl).decode("utf-8"))

    def do_GET(self):
        if not self._validate_host():
            return
        parsed = urlparse(self.path)
        if parsed.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return

        if parsed.path in ("/", "/index.html"):
            fp = os.path.join(WEB_DIR, "index.html")
            with open(fp, "rb") as f:
                raw = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if parsed.path == "/api/env":
            env = {"ok": True}
            for k, fn in [("ffmpeg", find_ffmpeg), ("ffprobe", find_ffprobe), ("gyroflow", find_gyroflow)]:
                try:
                    env[k] = fn()
                except Exception as e:
                    env[k] = None
                    env["ok"] = False
                    env[f"{k}_err"] = _fmt_exc(e)
            try:
                import numpy as _np  # noqa
                env["numpy"] = _np.__version__
            except Exception:
                env["numpy"] = None
                env["ok"] = False
            self._send_json(env)
            return

        if parsed.path == "/api/audio-presets":
            self._send_json(get_audio_presets_schema())
            return

        if parsed.path == "/api/preview-audio":
            qs = parse_qs(parsed.query)
            token = (qs.get("token") or [""])[0].strip()
            if not re.fullmatch(r"[0-9a-f]{8,32}", token):
                self._send_json({"error": "无效的试听令牌"}, 400)
                return
            wav_path = os.path.join(PREVIEW_DIR, f"preview_{token}.wav")
            if not os.path.isfile(wav_path):
                self._send_json({"error": "试听音频不存在或已被清理，请重新生成"}, 404)
                return
            self._send_wav_with_range(wav_path)
            return

        if parsed.path == "/api/job-status":
            qs = parse_qs(parsed.query)
            jid = (qs.get("id") or [""])[0]
            with JOBS_LOCK:
                job = JOBS.get(jid)
                snap = copy.deepcopy(job) if job else None
            if snap is None:
                self._send_json({"error": "任务不存在"}, 404)
                return
            self._send_json(snap)
            return

        self._send_json({"error": "Not Found"}, 404)

    def do_POST(self):
        if not self._validate_host():
            return
        if not self._validate_json_content_type():
            return
        parsed = urlparse(self.path)
        try:
            body = self._read_json()

            if parsed.path == "/api/pick-file":
                kind = body.get("kind", "video")
                if kind == "folder":
                    p = _pick_dialog("folder", "选择外场素材文件夹")
                    self._send_json({"path": p, "meta": None})
                    return
                if kind == "video_multi":
                    paths = _pick_dialog(
                        "files",
                        "选择 1 个或多个 DJI O3/O4 原始 MP4 分段（可按 Ctrl/Shift 多选）",
                        [("DJI 视频", "*.mp4;*.MP4;*.mov;*.MOV"), ("所有文件", "*.*")],
                    )
                    metas = []
                    for vp in paths:
                        if vp and os.path.isfile(vp):
                            try:
                                m = probe_video_info(vp)
                                m["start_ts"] = _parse_dji_filename_ts(m["name"]) or os.path.getmtime(vp)
                                metas.append(m)
                            except Exception:
                                metas.append({"path": vp, "name": os.path.basename(vp)})
                    metas.sort(
                        key=lambda m: (
                            _parse_dji_filename_ts(m.get("name", "")) or m.get("start_ts") or 0.0,
                            _parse_dji_filename_seq(m.get("name", "")) or 0,
                            m.get("name", "").lower(),
                        )
                    )
                    ordered_paths = [m["path"] for m in metas]
                    self._send_json(
                        {
                            "paths": ordered_paths,
                            "path": ordered_paths[0] if ordered_paths else "",
                            "metas": metas,
                            "meta": metas[0] if metas else None,
                        }
                    )
                    return

                if kind == "video":
                    p = _pick_dialog(
                        "file",
                        "选择 DJI O3/O4 原始 MP4 视频",
                        [("DJI 视频", "*.mp4;*.MP4;*.mov;*.MOV"), ("所有文件", "*.*")],
                    )
                elif kind == "bbl":
                    p = _pick_dialog(
                        "file",
                        "选择 Betaflight 黑匣子 (.bbl / .bfl)",
                        [("黑匣子日志", "*.bbl;*.bfl;*.BBL;*.BFL"), ("所有文件", "*.*")],
                    )
                elif kind == "log":
                    p = _pick_dialog(
                        "file",
                        "选择 EdgeTX 遥控器日志 (fpvmux_log / flylog .log)",
                        [("遥控器日志", "*.log;*.LOG"), ("所有文件", "*.*")],
                    )
                else:
                    p = _pick_dialog("file", "选择文件")
                meta = None
                if p and kind == "video" and os.path.isfile(p):
                    try:
                        meta = probe_video_info(p)
                    except Exception:
                        pass
                self._send_json({"path": p, "meta": meta})
                return

            if parsed.path == "/api/scan-folder":
                folder = (body.get("folder") or "").strip()
                res = scan_folder_and_pair(folder)
                self._send_json(res)
                return

            if parsed.path == "/api/preview-audio":
                if not PREVIEW_LOCK.acquire(blocking=False):
                    self._send_json({"error": "正在渲染上一次试听音频，请稍候 1~2 秒"}, 409)
                    return
                try:
                    res = _generate_preview_audio(body)
                finally:
                    PREVIEW_LOCK.release()
                self._send_json(res)
                return

            if parsed.path == "/api/run-job":
                if not PIPELINE_LOCK.acquire(blocking=False):
                    self._send_json({"error": "当前已有任务正在执行，请等待当前任务结束后再开始新任务"}, 409)
                    return
                jid = uuid.uuid4().hex[:10]
                with JOBS_LOCK:
                    JOBS[jid] = {
                        "id": jid,
                        "status": "running",
                        "progress": 0.0,
                        "current_item": "初始化任务...",
                        "logs": [],
                        "results": [],
                        "failed": [],
                        "error": None,
                    }
                    _prune_old_jobs_locked()
                try:
                    th = threading.Thread(target=_run_pipeline_worker, args=(jid, body), daemon=True)
                    th.start()
                except Exception:
                    PIPELINE_LOCK.release()
                    raise
                self._send_json({"job_id": jid})
                return

            if parsed.path == "/api/open-gyroflow":
                fp = (body.get("path") or "").strip()
                if not fp or not os.path.isfile(fp):
                    self._send_json({"error": "文件不存在"}, 400)
                    return
                gf = find_gyroflow()
                subprocess.Popen([gf, "--open", fp], creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))
                self._send_json({"ok": True})
                return

            if parsed.path == "/api/open-folder":
                fp = (body.get("path") or "").strip()
                if not fp or not os.path.exists(fp):
                    self._send_json({"error": "路径不存在"}, 400)
                    return
                abs_fp = os.path.abspath(fp)
                if os.path.isfile(abs_fp):
                    subprocess.Popen(f'explorer.exe /select,"{abs_fp}"')
                else:
                    subprocess.Popen(["explorer.exe", abs_fp])
                self._send_json({"ok": True})
                return

            self._send_json({"error": "Unknown API"}, 404)
        except Exception as e:
            self._send_json({"error": _fmt_exc(e), "trace": traceback.format_exc()}, 500)


def find_free_port(start_port: int = 18765) -> int:
    for port in range(start_port, start_port + 30):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("找不到可用本地端口")


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else find_free_port(18765)
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}"
    print(f"FPV_AUDIO_MUX_READY {url}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
