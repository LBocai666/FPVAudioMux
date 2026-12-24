import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import tempfile
import threading
import wave
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

_EXEC_CACHE: Dict[str, str] = {}
_EXEC_CACHE_LOCK = threading.Lock()


def find_executable(name: str, extra_paths: Optional[List[str]] = None) -> Optional[str]:
    found = shutil.which(name)
    if found:
        return found
    for p in (extra_paths or []):
        if os.path.isfile(p):
            return p
    local_app = os.environ.get("LOCALAPPDATA", "")
    winget_root = os.path.join(local_app, "Microsoft", "WinGet", "Packages")
    if os.path.isdir(winget_root):
        target = name if name.lower().endswith(".exe") else f"{name}.exe"
        for root, _, files in os.walk(winget_root):
            if target in files:
                return os.path.join(root, target)
    return None


def _cached_find_executable(
    cache_key: str,
    name: str,
    extra_paths: Optional[List[str]] = None,
    err_msg: str = "",
) -> str:
    with _EXEC_CACHE_LOCK:
        cached = _EXEC_CACHE.get(cache_key)
    if cached and os.path.isfile(cached):
        return cached
    p = find_executable(name, extra_paths)
    if not p:
        raise RuntimeError(err_msg or f"未找到 {name}")
    with _EXEC_CACHE_LOCK:
        _EXEC_CACHE[cache_key] = p
    return p


def find_ffmpeg() -> str:
    return _cached_find_executable(
        "ffmpeg",
        "ffmpeg.exe",
        err_msg="未找到 ffmpeg.exe，请确认 FFmpeg 已安装",
    )


def find_ffprobe() -> str:
    return _cached_find_executable(
        "ffprobe",
        "ffprobe.exe",
        err_msg="未找到 ffprobe.exe，请确认 FFmpeg 已安装",
    )


def find_gyroflow() -> str:
    return _cached_find_executable(
        "gyroflow",
        "Gyroflow.exe",
        [
            r"D:\Gyroflow\Gyroflow.exe",
            r"D:\Gyroflow-nightly\Gyroflow.exe",
            r"C:\Program Files\Gyroflow\Gyroflow.exe",
            os.path.join(os.environ.get("LOCALAPPDATA", ""), "Gyroflow", "Gyroflow.exe"),
        ],
        err_msg="未找到 Gyroflow.exe（默认查找 D:\\Gyroflow\\Gyroflow.exe）",
    )


def _pack_box(typ: bytes, payload: bytes) -> bytes:
    size = 8 + len(payload)
    if size <= 0xFFFFFFFF:
        return struct.pack(">I4s", size, typ) + payload
    return struct.pack(">I4sQ", 1, typ, 16 + len(payload)) + payload


def _read_atoms_buf(buf: bytes, start: int, end: int, strict: bool = False):
    atoms = []
    pos = start
    while pos + 8 <= end:
        size, typ = struct.unpack(">I4s", buf[pos : pos + 8])
        hdr = 8
        if size == 1:
            if pos + 16 > end:
                if strict:
                    raise RuntimeError(f"MP4 原子 64 位扩展头被截断: {typ!r} pos={pos}")
                break
            size = struct.unpack(">Q", buf[pos + 8 : pos + 16])[0]
            hdr = 16
        elif size == 0:
            size = end - pos
        if size < hdr or pos + size > end:
            if strict:
                raise RuntimeError(
                    f"MP4 原子越界或被截断: {typ!r} pos={pos} size={size} end={end}"
                )
            break
        atoms.append((typ, pos, size, hdr))
        pos += size
    if strict and pos != end:
        raise RuntimeError(f"MP4 原子尾部残留未完整字节: pos={pos} end={end}")
    return atoms


def _find_atom_buf(buf: bytes, start: int, end: int, target: bytes, strict: bool = False):
    for typ, pos, size, hdr in _read_atoms_buf(buf, start, end, strict=strict):
        if typ == target:
            return (pos, size, hdr)
    return None


def _parse_mvhd_payload(pl: bytes) -> Dict:
    if len(pl) < 20:
        raise RuntimeError("MP4 mvhd 原子长度异常")
    ver = pl[0]
    if ver == 0:
        if len(pl) < 100:
            raise RuntimeError("MP4 mvhd (v0) 原子被截断")
        ts, dur = struct.unpack(">II", pl[12:20])
        next_id = struct.unpack(">I", pl[96:100])[0]
    elif ver == 1:
        if len(pl) < 112:
            raise RuntimeError("MP4 mvhd (v1) 原子被截断")
        ts, dur = struct.unpack(">IQ", pl[20:32])
        next_id = struct.unpack(">I", pl[108:112])[0]
    else:
        raise RuntimeError(f"不支持的 mvhd 版本: {ver}")
    return {
        "version": ver,
        "timescale": ts,
        "duration_units": dur,
        "duration_s": dur / float(ts) if ts else 0.0,
        "next_track_id": next_id,
    }


def _parse_mdhd_payload(pl: bytes) -> Tuple[int, int, int]:
    if len(pl) < 20:
        raise RuntimeError("MP4 mdhd 原子长度异常")
    ver = pl[0]
    if ver == 0:
        if len(pl) < 24:
            raise RuntimeError("MP4 mdhd (v0) 原子被截断")
        ts, dur = struct.unpack(">II", pl[12:20])
    elif ver == 1:
        if len(pl) < 36:
            raise RuntimeError("MP4 mdhd (v1) 原子被截断")
        ts, dur = struct.unpack(">IQ", pl[20:32])
    else:
        raise RuntimeError(f"不支持的 mdhd 版本: {ver}")
    return ver, ts, dur


def read_mp4_mvhd(mp4_path: str) -> Dict:
    """Fast read-only MP4 top-level layout & mvhd duration/timescale with truncation check."""
    file_size = os.path.getsize(mp4_path)
    if file_size < 16:
        raise RuntimeError(f"MP4 文件过小或损坏: {os.path.basename(mp4_path)}")
    top = []
    mvhd_info = {}
    with open(mp4_path, "rb") as f:
        pos = 0
        while pos + 8 <= file_size:
            f.seek(pos)
            hdr = f.read(8)
            if len(hdr) < 8:
                raise RuntimeError(f"MP4 顶层原子头读取不完整: {os.path.basename(mp4_path)}")
            size, typ = struct.unpack(">I4s", hdr)
            hlen = 8
            if size == 1:
                ext = f.read(8)
                if len(ext) < 8:
                    raise RuntimeError(f"MP4 顶层 64 位原子头被截断: {os.path.basename(mp4_path)}")
                size = struct.unpack(">Q", ext)[0]
                hlen = 16
            elif size == 0:
                size = file_size - pos
            if size < hlen or pos + size > file_size:
                raise RuntimeError(
                    f"MP4 文件损坏或被截断（顶层原子 {typ!r} 越界: pos={pos}, size={size}, file_size={file_size}）"
                )
            top.append((typ, pos, size, hlen))
            if typ == b"moov":
                f.seek(pos + hlen)
                # Only read first 4KB to locate mvhd quickly; must stay non-strict
                moov_buf = f.read(min(size - hlen, 4096))
                m = _find_atom_buf(moov_buf, 0, len(moov_buf), b"mvhd", strict=False)
                if m:
                    pl = moov_buf[m[0] + m[2] : m[0] + m[1]]
                    mvhd_info = _parse_mvhd_payload(pl)
            pos += size
        if pos != file_size:
            raise RuntimeError(
                f"MP4 顶层原子未完整覆盖文件末尾（疑似拷贝中断截断: pos={pos}, file_size={file_size}）"
            )
    return {
        "file_size": file_size,
        "top_boxes": [(t.decode("latin1", "replace"), p, s, h) for t, p, s, h in top],
        "moov_at_end": bool(top and top[-1][0] == b"moov"),
        "mvhd": mvhd_info,
    }


def _read_video_track_exact_duration_s(mp4_path: str) -> float:
    """Return exact video track duration from mdhd (falls back to mvhd if needed)."""
    info = read_mp4_mvhd(mp4_path)
    moov_box = next((b for b in info["top_boxes"] if b[0] == "moov"), None)
    if moov_box:
        _, mpos, msz, mhdr = moov_box
        with open(mp4_path, "rb") as f:
            f.seek(mpos)
            mbuf = f.read(msz)
        if len(mbuf) == msz:
            for typ, pos, size, hdr in _read_atoms_buf(mbuf, mhdr, msz, strict=True):
                if typ == b"trak":
                    mdia = _find_atom_buf(mbuf, pos + hdr, pos + size, b"mdia", strict=True)
                    if not mdia:
                        continue
                    hdlr = _find_atom_buf(mbuf, mdia[0] + mdia[2], mdia[0] + mdia[1], b"hdlr", strict=True)
                    if hdlr and mbuf[hdlr[0] + hdlr[2] + 8 : hdlr[0] + hdlr[2] + 12] == b"vide":
                        mdhd = _find_atom_buf(mbuf, mdia[0] + mdia[2], mdia[0] + mdia[1], b"mdhd", strict=True)
                        if mdhd:
                            _, ts, dur = _parse_mdhd_payload(mbuf[mdhd[0] + mdhd[2] : mdhd[0] + mdhd[1]])
                            if ts > 0 and dur > 0:
                                return dur / float(ts)
    return float(info["mvhd"].get("duration_s", 0.0))


def probe_video_info(mp4_path: str) -> Dict:
    ffprobe = find_ffprobe()
    cmd = [
        ffprobe,
        "-hide_banner",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        mp4_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe 读取失败: {res.stderr.strip()}")
    data = json.loads(res.stdout)
    streams = data.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video" and s.get("codec_name") != "mjpeg"), None)
    has_djmd = any(s.get("codec_tag_string") == "djmd" for s in streams)
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    fmt = data.get("format", {})
    mvhd = read_mp4_mvhd(mp4_path)["mvhd"]
    dur_s = mvhd.get("duration_s") or float(fmt.get("duration", 0) or 0)
    fps_str = (v_stream or {}).get("r_frame_rate", "0/1")
    try:
        num, den = fps_str.split("/")
        fps = float(num) / float(den)
    except Exception:
        fps = 0.0
    tags = fmt.get("tags", {})
    return {
        "path": mp4_path,
        "name": os.path.basename(mp4_path),
        "size": os.path.getsize(mp4_path),
        "duration_s": dur_s,
        "width": (v_stream or {}).get("width", 0),
        "height": (v_stream or {}).get("height", 0),
        "codec": (v_stream or {}).get("codec_name", ""),
        "fps": round(fps, 3),
        "has_djmd": has_djmd,
        "has_audio": has_audio,
        "encoder": tags.get("encoder", ""),
        "creation_time": tags.get("creation_time", ""),
    }


def _stable_cache_key(file_path: str) -> str:
    st = os.stat(file_path)
    raw = f"{os.path.abspath(file_path).lower()}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def _gyroflow_export_parsed_imu(
    mp4_path: str,
    out_json: str,
    gyro_file: Optional[str] = None,
    timeout_s: int = 600,
) -> Dict:
    gf = find_gyroflow()
    part_json = f"{out_json}.{os.getpid()}.{threading.get_ident()}.part.json"
    cmd = [gf, mp4_path]
    if gyro_file:
        cmd += ["-g", gyro_file]
    cmd += ["--export-metadata", f"2:{part_json}", "-f"]
    try:
        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"Gyroflow 提取陀螺仪数据超时（超过 {timeout_s} 秒），请检查原片或关闭异常弹窗")

        if res.returncode != 0:
            detail = (res.stderr or res.stdout or "").strip()
            raise RuntimeError(f"Gyroflow 导出陀螺仪元数据失败 (exit={res.returncode}):\n{detail}")
        if not os.path.isfile(part_json):
            detail = (res.stderr or res.stdout or "").strip()
            raise RuntimeError(f"Gyroflow 未生成元数据文件:\n{detail}")

        with open(part_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise RuntimeError("Gyroflow 导出的元数据 JSON 格式无效")
        os.replace(part_json, out_json)
        return data
    finally:
        if os.path.exists(part_json):
            try:
                os.remove(part_json)
            except OSError:
                pass


def _load_or_export_imu_json(
    cache_path: str,
    mp4_path: str,
    gyro_file: Optional[str],
    hit_msg: str,
    miss_msg: str,
    emit: Callable[[str], None],
) -> Dict:
    if os.path.isfile(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and (data.get("quaternions") or data.get("raw_imu")):
                emit(hit_msg)
                return data
            raise ValueError("缓存内容缺少有效陀螺仪字段")
        except Exception:
            emit("检测到损坏或无效的陀螺仪缓存，已自动清理并重新提取...")
            try:
                os.remove(cache_path)
            except OSError:
                pass
    emit(miss_msg)
    return _gyroflow_export_parsed_imu(mp4_path, cache_path, gyro_file=gyro_file)


def _o4_quaternions_to_omega(parsed_json: Dict) -> Tuple[np.ndarray, np.ndarray]:
    qdict = parsed_json.get("quaternions") or {}
    if len(qdict) >= 50:
        items = sorted((int(k), v) for k, v in qdict.items())
        t_q = np.array([k / 1e6 for k, _ in items], dtype=np.float64)
        q = np.array([v for _, v in items], dtype=np.float64)  # [x, y, z, w]
        q1 = q[1:].copy()
        q1[np.sum(q[:-1] * q[1:], axis=1) < 0] *= -1
        x0, y0, z0, w0 = q[:-1, 0], q[:-1, 1], q[:-1, 2], q[:-1, 3]
        x1, y1, z1, w1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
        # conj(q0) * q1
        dw = w0 * w1 + x0 * x1 + y0 * y1 + z0 * z1
        dx = w0 * x1 - x0 * w1 - y0 * z1 + z0 * y1
        dy = w0 * y1 + x0 * z1 - y0 * w1 - z0 * x1
        dz = w0 * z1 - x0 * y1 + y0 * x1 - z0 * w1
        dt_q = np.diff(t_q)
        vnorm = np.sqrt(dx * dx + dy * dy + dz * dz)
        ang = 2.0 * np.arctan2(vnorm, np.clip(dw, -1.0, 1.0))
        sc = np.degrees(ang / np.maximum(dt_q, 1e-6)) / np.maximum(vnorm, 1e-12)
        w_o4 = np.stack([dx * sc, dy * sc, dz * sc], axis=1)
        t_o4 = 0.5 * (t_q[:-1] + t_q[1:])
        return t_o4, w_o4

    raw = parsed_json.get("raw_imu") or []
    if len(raw) >= 50:
        t_o4 = np.array([r["timestamp_ms"] / 1000.0 for r in raw], dtype=np.float64)
        w_o4 = np.array([r["gyro"] for r in raw], dtype=np.float64)
        return t_o4, w_o4

    raise RuntimeError("视频文件中未检测到可用的 DJI 陀螺仪数据（请确认拍摄时关闭了机内增稳并保留原始 MP4）")


def _normalize_mp4_paths(mp4_paths: Union[str, Sequence[str]]) -> List[str]:
    if isinstance(mp4_paths, str):
        return [mp4_paths]
    out = [p for p in mp4_paths if p]
    if not out:
        raise RuntimeError("未提供有效的 MP4 视频路径")
    return out


def _load_o4_omega_sequence(
    mp4_paths: Sequence[str],
    cache_dir: str,
    emit: Callable[[str], None],
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Load and stitch O4 IMU angular velocities across 1 or more sequential DJI split MP4 files."""
    t_parts: List[np.ndarray] = []
    w_parts: List[np.ndarray] = []
    offset_s = 0.0
    total_n = len(mp4_paths)
    for idx, p in enumerate(mp4_paths):
        key = _stable_cache_key(p)
        o4_json_path = os.path.join(cache_dir, f"o4_{key}.json")
        tag = f"（分段 {idx+1}/{total_n}: {os.path.basename(p)}）" if total_n > 1 else ""
        d_o4 = _load_or_export_imu_json(
            o4_json_path,
            p,
            gyro_file=None,
            hit_msg=f"命中 O4 机载陀螺仪缓存{tag}",
            miss_msg=f"正在通过 Gyroflow 提取 O4 原片 2000Hz 机载陀螺仪{tag}...",
            emit=emit,
        )
        t_i, w_i = _o4_quaternions_to_omega(d_o4)
        seg_dur = _read_video_track_exact_duration_s(p)
        if seg_dur <= 0:
            seg_dur = float(t_i[-1])
        t_parts.append(t_i + offset_s)
        w_parts.append(w_i)
        offset_s += seg_dur

    if total_n == 1:
        return t_parts[0], w_parts[0], offset_s
    t_all = np.concatenate(t_parts)
    w_all = np.concatenate(w_parts, axis=0)
    # Guarantee strictly increasing timestamps across segment seam for np.interp
    keep = np.concatenate(([True], np.diff(t_all) > 1e-9))
    return t_all[keep], w_all[keep], offset_s


def _smooth3(arr: np.ndarray, w: int) -> np.ndarray:
    k = np.ones(w, dtype=np.float64) / float(w)
    return np.stack([np.convolve(arr[:, c], k, mode="same") for c in range(3)], axis=1)


def _fft_xcorr(a: np.ndarray, b: np.ndarray, fs: float, max_lag_s: float) -> Tuple[float, float, float]:
    """
    Generalized multi-channel (1D or ND) FFT cross-correlation.
    Finds tau such that b(t + tau) best aligns with a(t).
    Returns (tau_s, correlation_r, effective_max_search_s).
    """
    a2 = a[:, None] if a.ndim == 1 else a
    b2 = b[:, None] if b.ndim == 1 else b
    a0 = a2 - a2.mean(axis=0, keepdims=True)
    b0 = b2 - b2.mean(axis=0, keepdims=True)
    n = 1 << int(math.ceil(math.log2(len(a0) + len(b0))))
    cc = np.zeros(n, dtype=np.float64)
    for c in range(a0.shape[1]):
        cc += np.fft.irfft(np.conj(np.fft.rfft(a0[:, c], n)) * np.fft.rfft(b0[:, c], n), n)
    max_k = min(int(round(max_lag_s * fs)), max(len(a0), len(b0)) - 10)
    max_k = max(1, max_k)
    lags = np.arange(-max_k, max_k + 1)
    vals = cc[lags % n]
    bi = int(np.argmax(vals))
    bk = int(lags[bi])
    sub = 0.0
    if 0 < bi < len(vals) - 1:
        y0, y1, y2 = vals[bi - 1], vals[bi], vals[bi + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            sub = 0.5 * (y0 - y2) / denom
    tau = (bk + sub) / fs
    if bk >= 0:
        L = min(len(a0), len(b0) - bk)
        seg_a = a0[:L]
        seg_b = b0[bk : bk + L]
    else:
        kk = -bk
        L = min(len(a0) - kk, len(b0))
        seg_a = a0[kk : kk + L]
        seg_b = b0[:L]
    if L > 10:
        sa = seg_a - seg_a.mean(axis=0, keepdims=True)
        sb = seg_b - seg_b.mean(axis=0, keepdims=True)
        na = float(np.linalg.norm(sa))
        nb = float(np.linalg.norm(sb))
        r = float(np.sum(sa * sb) / (na * nb)) if (na > 0 and nb > 0) else 0.0
    else:
        r = 0.0
    return float(tau), float(r), float(max_k / fs)


def _compute_max_search_s(dur_a: float, dur_b: float) -> float:
    upper = max(1.0, max(dur_a, dur_b) - 2.0)
    desired = max(30.0, abs(dur_a - dur_b) + 15.0)
    return min(upper, desired)


def align_bbl_to_o4(
    mp4_path: Union[str, Sequence[str]],
    bbl_path: str,
    cache_dir: str,
    log_cb: Optional[Callable[[str], None]] = None,
) -> Dict:
    """Method A: 3D Gyro-to-Gyro cross-correlation between DJI O4 IMU (single or split) and Betaflight BBL."""
    def emit(msg: str):
        if log_cb:
            log_cb(msg)

    os.makedirs(cache_dir, exist_ok=True)
    mp4_paths = _normalize_mp4_paths(mp4_path)
    t_o4, w_o4, o4_total_dur = _load_o4_omega_sequence(mp4_paths, cache_dir, emit)

    bbl_key = _stable_cache_key(bbl_path)
    bbl_json_path = os.path.join(cache_dir, f"bbl_{bbl_key}.json")
    d_bbl = _load_or_export_imu_json(
        bbl_json_path,
        mp4_paths[0],
        gyro_file=bbl_path,
        hit_msg="命中黑匣子陀螺仪缓存",
        miss_msg="正在通过 Gyroflow 解码飞控黑匣子 (.bbl)...",
        emit=emit,
    )

    raw = d_bbl.get("raw_imu") or []
    if len(raw) < 50:
        raise RuntimeError("黑匣子 .bbl 文件中没有有效陀螺仪帧（可能是未开启录制开关的 6KB 空日志）")
    t_bbl = np.array([r["timestamp_ms"] / 1000.0 for r in raw], dtype=np.float64)
    g_bbl = np.array([r["gyro"] for r in raw], dtype=np.float64)

    fs = 500.0
    dt = 1.0 / fs
    grid_o4 = np.arange(0.0, t_o4[-1], dt)
    grid_bbl = np.arange(0.0, t_bbl[-1], dt)
    wo = _smooth3(np.stack([np.interp(grid_o4, t_o4, w_o4[:, c]) for c in range(3)], axis=1), 9)
    wb = _smooth3(np.stack([np.interp(grid_bbl, t_bbl, g_bbl[:, c]) for c in range(3)], axis=1), 9)

    max_search = _compute_max_search_s(float(t_o4[-1]), float(t_bbl[-1]))
    # Stage 1: rotation-invariant magnitude correlation for coarse offset
    tau_coarse, _, eff_max_1 = _fft_xcorr(np.linalg.norm(wo, axis=1), np.linalg.norm(wb, axis=1), fs, max_search)
    k0 = int(round(tau_coarse * fs))

    # Stage 2: SVD Procrustes rotation fit (supports arbitrary camera/FC mounting angles)
    if k0 >= 0:
        L = min(len(wo), len(wb) - k0)
        A = wb[k0 : k0 + L]
        B = wo[:L]
    else:
        kk = -k0
        L = min(len(wo) - kk, len(wb))
        A = wb[:L]
        B = wo[kk : kk + L]
    if L < 50:
        raise RuntimeError("黑匣子与视频重叠时长过短，无法完成 3D 姿态匹配，疑似配对错误")
    A0 = A - A.mean(axis=0)
    B0 = B - B.mean(axis=0)
    U, _, Vt = np.linalg.svd(A0.T @ B0)
    R = U @ Vt
    wb_rot = wb @ R

    # Stage 3: 3D vector FFT cross-correlation
    tau_3d, r_3d, eff_max_3 = _fft_xcorr(wo, wb_rot, fs, max_search)
    eff_max = min(eff_max_1, eff_max_3)

    # Quality gate (P0-1): reject low correlation, boundary peak, or coarse/3D divergence
    R_MIN = 0.50
    if r_3d < R_MIN or abs(tau_3d) >= eff_max - 0.05 or abs(tau_3d - tau_coarse) > 0.25:
        raise RuntimeError(
            f"黑匣子对齐置信度不足（r={r_3d:.3f}，粗对齐={tau_coarse*1000:+.0f}ms，"
            f"3D对齐={tau_3d*1000:+.0f}ms，搜索范围=±{eff_max:.1f}s），疑似配对错误或非同一趟飞行"
        )

    # Stage 4: Multi-window drift & consistency check with outlier filtering (P0-4 & P2-6)
    overlap_start = max(0.0, -tau_3d)
    overlap_end = min(float(t_o4[-1]), float(t_bbl[-1]) - tau_3d)
    dur_overlap = overlap_end - overlap_start
    win_pts = []
    if dur_overlap >= 24.0:
        win_s = min(12.0, dur_overlap / 4.0)
        t_start = overlap_start + 2.0
        t_end = overlap_end - win_s - 2.0
        if t_end > t_start + 2.0:
            for t0 in np.linspace(t_start, t_end, 5):
                i0 = int(t0 * fs)
                i1 = int((t0 + win_s) * fs)
                pad = int(0.4 * fs)
                b0i = max(0, int((t0 + tau_3d) * fs) - pad)
                b1i = min(len(wb_rot), int((t0 + tau_3d + win_s) * fs) + pad)
                if b1i - b0i <= i1 - i0 + 4:
                    continue
                sa = wo[i0:i1] - wo[i0:i1].mean(axis=0)
                sb = wb_rot[b0i:b1i] - wb_rot[b0i:b1i].mean(axis=0)
                nn = 1 << int(math.ceil(math.log2(len(sa) + len(sb))))
                ccc = sum(
                    np.fft.irfft(np.conj(np.fft.rfft(sa[:, c], nn)) * np.fft.rfft(sb[:, c], nn), nn)
                    for c in range(3)
                )
                n_lags = len(sb) - len(sa) + 1
                vv = ccc[:n_lags]
                bii = int(np.argmax(vv))
                # Reject boundary peaks
                if bii <= 0 or bii >= n_lags - 1:
                    continue
                sb_seg = sb[bii : bii + len(sa)]
                sb_seg0 = sb_seg - sb_seg.mean(axis=0)
                denom_norm = float(np.linalg.norm(sa) * np.linalg.norm(sb_seg0))
                r_win = float(np.sum(sa * sb_seg0) / denom_norm) if denom_norm > 1e-12 else 0.0
                if r_win < 0.60:
                    continue
                ssub = 0.0
                denom = vv[bii - 1] - 2.0 * vv[bii] + vv[bii + 1]
                if abs(denom) > 1e-12:
                    ssub = 0.5 * (vv[bii - 1] - vv[bii + 1]) / denom
                ab = (b0i - i0 + bii + ssub) / fs
                if abs(ab - tau_3d) > 0.05:
                    continue
                win_pts.append((float(t0 + win_s / 2.0), float(ab)))

    drift_ppm = 0.0
    max_res_ms = 0.0
    if len(win_pts) >= 3:
        ts_m = np.array([p[0] for p in win_pts])
        offs = np.array([p[1] for p in win_pts])
        sl, ic = np.polyfit(ts_m, offs, 1)
        drift_ppm = float(sl * 1e6)
        max_res_ms = float(np.max(np.abs((offs - (sl * ts_m + ic)) * 1000.0)))
        if max_res_ms > 10.0:
            emit(
                f"多窗口漂移拟合残差较大 ({max_res_ms:.2f} ms > 10 ms)，自动回退采用全局 3D 偏移 {tau_3d*1000:+.1f} ms"
            )
            tau_final = float(tau_3d)
        else:
            # Midpoint of actual overlap interval (avoids extrapolation)
            mid_t = 0.5 * (overlap_start + overlap_end)
            tau_final = float(sl * mid_t + ic)
    else:
        tau_final = float(tau_3d)

    emit(
        f"双陀螺仪 3D 对齐完成: 偏移 {tau_final*1000:+.1f} ms | 相关系数 r={r_3d:.3f} | 漂移 {drift_ppm:+.1f} ppm | 最大残差 {max_res_ms:.2f} ms（有效窗口 {len(win_pts)}/5）"
    )
    return {
        "method": "bbl_3d_gyro",
        "offset_s": tau_final,
        "offset_ms": round(tau_final * 1000.0, 2),
        "correlation": round(r_3d, 4),
        "drift_ppm": round(drift_ppm, 2),
        "max_residual_ms": round(max_res_ms, 2),
        "o4_duration_s": round(float(o4_total_dur), 3),
        "log_duration_s": round(float(t_bbl[-1]), 3),
    }


def parse_flylog(log_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Parse FPVSound flylog.lua .log (elapsed_sec, throttle, yaw, pitch, roll) with monotonic check."""
    rows = []
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            parts = s.split(",")
            if len(parts) < 5:
                continue
            try:
                rows.append([float(x) for x in parts[:5]])
            except ValueError:
                continue
    if len(rows) < 20:
        raise RuntimeError("遥控器 .log 文件行数过少或格式异常")
    arr = np.array(rows, dtype=np.float64)
    t = arr[:, 0]
    dt = np.diff(t)
    if np.any(dt < 0):
        raise RuntimeError("遥控器 .log 时间列出现倒退或重置（非单调递增），请检查日志文件是否损坏")
    # Deduplicate rare identical timestamps while guaranteeing strict monotonicity for np.interp
    if np.any(dt == 0):
        keep = np.concatenate(([True], dt > 0))
        arr = arr[keep]
        t = arr[:, 0]
    if len(t) < 20 or not np.all(np.diff(t) > 0):
        raise RuntimeError("遥控器 .log 有效递增时间点过少或格式异常")
    return t, arr[:, 1:5]  # t, [thr, yaw, pitch, roll]


def align_flylog_to_o4(
    mp4_path: Union[str, Sequence[str]],
    log_path: str,
    cache_dir: str,
    response_comp_ms: float = 20.0,
    log_cb: Optional[Callable[[str], None]] = None,
) -> Dict:
    """Method B: 3D Stick-to-Gyro cross-correlation between PA01 FLY.log and DJI O4 IMU (single or split)."""
    def emit(msg: str):
        if log_cb:
            log_cb(msg)

    os.makedirs(cache_dir, exist_ok=True)
    mp4_paths = _normalize_mp4_paths(mp4_path)
    t_o4, w_o4, o4_total_dur = _load_o4_omega_sequence(mp4_paths, cache_dir, emit)

    t_log, cols = parse_flylog(log_path)
    sticks = cols[:, 1:4]  # [yaw, pitch, roll]

    fs = 100.0
    dt = 1.0 / fs
    wo = _smooth3(
        np.stack([np.interp(np.arange(0.0, t_o4[-1], dt), t_o4, w_o4[:, c]) for c in range(3)], axis=1),
        5,
    )
    ws = _smooth3(
        np.stack([np.interp(np.arange(0.0, t_log[-1], dt), t_log, sticks[:, c]) for c in range(3)], axis=1),
        5,
    )

    max_search = _compute_max_search_s(float(t_o4[-1]), float(t_log[-1]))
    tau_coarse, _, eff_max_1 = _fft_xcorr(np.linalg.norm(wo, axis=1), np.linalg.norm(ws, axis=1), fs, max_search)
    k0 = int(round(tau_coarse * fs))

    if k0 >= 0:
        L = min(len(wo), len(ws) - k0)
        A = ws[k0 : k0 + L]
        B = wo[:L]
    else:
        kk = -k0
        L = min(len(wo) - kk, len(ws))
        A = ws[:L]
        B = wo[kk : kk + L]
    if L < 30:
        raise RuntimeError("遥控器日志与视频重叠时长过短，无法完成摇杆-陀螺仪匹配，疑似配对错误")
    A0 = A - A.mean(axis=0)
    B0 = B - B.mean(axis=0)
    M, _, _, _ = np.linalg.lstsq(A0, B0, rcond=None)
    ws_pred = (ws - ws.mean(axis=0)) @ M

    tau_raw, r_3d, eff_max_3 = _fft_xcorr(wo, ws_pred, fs, max_search)
    eff_max = min(eff_max_1, eff_max_3)

    # Quality gate (P0-1)
    R_MIN = 0.40
    if r_3d < R_MIN or abs(tau_raw) >= eff_max - 0.05 or abs(tau_raw - tau_coarse) > 0.25:
        raise RuntimeError(
            f"遥控器日志对齐置信度不足（r={r_3d:.3f}，粗对齐={tau_coarse*1000:+.0f}ms，"
            f"3D对齐={tau_raw*1000:+.0f}ms，搜索范围=±{eff_max:.1f}s），疑似配对错误或非同一趟飞行"
        )

    # Stick leads physical body angular velocity by ~20ms (ELRS + RC smoothing + inertia)
    tau_final = float(tau_raw + response_comp_ms / 1000.0)
    emit(
        f"摇杆-陀螺仪 3D 对齐完成: 原始 {tau_raw*1000:+.1f} ms + 响应补偿 {response_comp_ms:+.0f} ms = {tau_final*1000:+.1f} ms | 相关系数 r={r_3d:.3f}"
    )
    return {
        "method": "flylog_3d_stick",
        "offset_s": tau_final,
        "offset_ms": round(tau_final * 1000.0, 2),
        "raw_offset_ms": round(tau_raw * 1000.0, 2),
        "response_comp_ms": response_comp_ms,
        "correlation": round(r_3d, 4),
        "drift_ppm": None,
        "max_residual_ms": None,
        "o4_duration_s": round(float(o4_total_dur), 3),
        "log_duration_s": round(float(t_log[-1]), 3),
    }


def _load_audio_as_pcm16(
    audio_path: str,
    tmp_dir: str,
    log_cb: Optional[Callable[[str], None]] = None,
) -> Tuple[int, int, np.ndarray]:
    """Load WAV directly bit-exact if PCM16; otherwise decode via ffmpeg cleanly."""
    ext = os.path.splitext(audio_path)[1].lower()
    if ext == ".wav":
        try:
            with wave.open(audio_path, "rb") as wf:
                ch = wf.getnchannels()
                sw = wf.getsampwidth()
                sr = wf.getframerate()
                nf = wf.getnframes()
                if sw == 2:
                    raw = np.frombuffer(wf.readframes(nf), dtype=np.int16).copy()
                    return sr, ch, raw.reshape(-1, ch)
                if log_cb:
                    log_cb(f"提示：输入 WAV 位深为 {sw * 8}-bit（非 16-bit PCM），将转为 16-bit PCM 后封装无损 ALAC")
        except Exception:
            if log_cb:
                log_cb("提示：输入 WAV 为浮点或扩展格式，将通过 FFmpeg 解码为 16-bit PCM 后封装无损 ALAC")

    ffmpeg = find_ffmpeg()
    tmp_wav = os.path.join(tmp_dir, "decoded_input.wav")
    res = subprocess.run(
        [ffmpeg, "-y", "-v", "error", "-i", audio_path, "-c:a", "pcm_s16le", tmp_wav],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if res.returncode != 0:
        raise RuntimeError(f"解码输入音频失败: {res.stderr.strip()}")
    with wave.open(tmp_wav, "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        nf = wf.getnframes()
        raw = np.frombuffer(wf.readframes(nf), dtype=np.int16).copy()
        return sr, ch, raw.reshape(-1, ch)


def slice_and_encode_alac(
    audio_path: str,
    offset_s: float,
    target_duration_s: float,
    tmp_dir: str,
    min_coverage_ratio: float = 0.5,
    log_cb: Optional[Callable[[str], None]] = None,
) -> Tuple[str, str]:
    """
    Exact sample-level slicing/padding of audio to match video duration, then lossless ALAC encode.
    offset_s > 0: audio started BEFORE video -> trim first offset_s of audio.
    offset_s < 0: audio started AFTER video -> prepend silence before audio.
    Returns (aligned_wav_path, alac_mp4_path).
    """
    sr, ch, pcm = _load_audio_as_pcm16(audio_path, tmp_dir, log_cb=log_cb)
    target_frames = int(round(target_duration_s * sr))
    if target_frames <= 0:
        raise RuntimeError("目标视频时长无效，无法切片音频")
    shift_frames = int(round(offset_s * sr))
    fade_n = max(1, int(round(0.010 * sr)))  # 10ms click-free fade

    covered_frames = 0
    if shift_frames >= 0:
        if shift_frames >= len(pcm):
            sliced = np.zeros((0, ch), dtype=np.int16)
        else:
            sliced = pcm[shift_frames:].copy()
        out = np.zeros((target_frames, ch), dtype=np.int16)
        copy_n = min(len(sliced), target_frames)
        covered_frames = copy_n
        if copy_n > 0:
            if len(sliced) < target_frames and copy_n > fade_n:
                ramp = np.linspace(1.0, 0.0, fade_n, dtype=np.float64)[:, None]
                sliced[copy_n - fade_n : copy_n] = np.round(
                    sliced[copy_n - fade_n : copy_n].astype(np.float64) * ramp
                ).astype(np.int16)
            out[:copy_n] = sliced[:copy_n]
    else:
        lead_pad = -shift_frames
        out = np.zeros((target_frames, ch), dtype=np.int16)
        if lead_pad < target_frames:
            avail = min(len(pcm), target_frames - lead_pad)
            covered_frames = avail
            seg = pcm[:avail].copy()
            if avail > fade_n:
                ramp_in = np.linspace(0.0, 1.0, fade_n, dtype=np.float64)[:, None]
                seg[:fade_n] = np.round(seg[:fade_n].astype(np.float64) * ramp_in).astype(np.int16)
            if lead_pad + avail < target_frames and avail > fade_n:
                ramp_out = np.linspace(1.0, 0.0, fade_n, dtype=np.float64)[:, None]
                seg[-fade_n:] = np.round(seg[-fade_n:].astype(np.float64) * ramp_out).astype(np.int16)
            out[lead_pad : lead_pad + avail] = seg

    coverage = covered_frames / float(target_frames)
    if coverage < min_coverage_ratio:
        raise RuntimeError(
            f"对齐后有效音频仅覆盖视频时长的 {coverage * 100:.1f}%（低于 {min_coverage_ratio * 100:.0f}% 门槛），"
            f"疑似音频时长不足、偏移过大（{offset_s*1000:+.0f}ms）或日志配对错误"
        )

    aligned_wav = os.path.join(tmp_dir, "aligned_pcm16.wav")
    with wave.open(aligned_wav, "wb") as wo:
        wo.setnchannels(ch)
        wo.setsampwidth(2)
        wo.setframerate(sr)
        wo.writeframes(out.tobytes())

    alac_mp4 = os.path.join(tmp_dir, "aligned_alac.mp4")
    ffmpeg = find_ffmpeg()
    res = subprocess.run(
        [ffmpeg, "-y", "-v", "error", "-i", aligned_wav, "-c:a", "alac", alac_mp4],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if res.returncode != 0:
        raise RuntimeError(f"ALAC 无损编码失败: {res.stderr.strip()}")
    return aligned_wav, alac_mp4


def _patch_tkhd_payload(payload: bytes, new_track_id: Optional[int], new_dur: int) -> bytes:
    ba = bytearray(payload)
    ver = ba[0]
    if ver == 0 and new_dur > 0xFFFFFFFF:
        # Upgrade tkhd v0 -> v1 to hold 64-bit duration cleanly
        flags = payload[1:4]
        ctime, mtime, tid, res1, _dur = struct.unpack(">IIIII", payload[4:24])
        if new_track_id is not None:
            tid = new_track_id
        return (
            bytes([1])
            + flags
            + struct.pack(">QQIIQ", ctime, mtime, tid, res1, int(new_dur))
            + payload[24:]
        )
    if ver == 0:
        if new_track_id is not None:
            struct.pack_into(">I", ba, 12, int(new_track_id))
        struct.pack_into(">I", ba, 20, int(new_dur))
    elif ver == 1:
        if new_track_id is not None:
            struct.pack_into(">I", ba, 20, int(new_track_id))
        struct.pack_into(">Q", ba, 28, int(new_dur))
    else:
        raise RuntimeError(f"不支持的 tkhd 版本: {ver}")
    return bytes(ba)


def _patch_mdhd_payload(payload: bytes, new_dur: int) -> bytes:
    ba = bytearray(payload)
    ver = ba[0]
    if ver == 0 and new_dur > 0xFFFFFFFF:
        flags = payload[1:4]
        ctime, mtime, ts, _dur = struct.unpack(">IIII", payload[4:20])
        return bytes([1]) + flags + struct.pack(">QQIQ", ctime, mtime, ts, int(new_dur)) + payload[20:]
    if ver == 0:
        struct.pack_into(">I", ba, 16, int(new_dur))
    elif ver == 1:
        struct.pack_into(">Q", ba, 24, int(new_dur))
    else:
        raise RuntimeError(f"不支持的 mdhd 版本: {ver}")
    return bytes(ba)


def _patch_mvhd_payload(payload: bytes, new_dur: Optional[int], new_next_track_id: int) -> bytes:
    ba = bytearray(payload)
    ver = ba[0]
    if ver == 0 and new_dur is not None and new_dur > 0xFFFFFFFF:
        flags = payload[1:4]
        ctime, mtime, ts, _dur = struct.unpack(">IIII", payload[4:20])
        tail = bytearray(payload[20:])
        struct.pack_into(">I", tail, 76, int(new_next_track_id))
        return bytes([1]) + flags + struct.pack(">QQIQ", ctime, mtime, ts, int(new_dur)) + bytes(tail)
    if ver == 0:
        if new_dur is not None:
            struct.pack_into(">I", ba, 16, int(new_dur))
        struct.pack_into(">I", ba, 96, int(new_next_track_id))
    elif ver == 1:
        if new_dur is not None:
            struct.pack_into(">Q", ba, 24, int(new_dur))
        struct.pack_into(">I", ba, 108, int(new_next_track_id))
    else:
        raise RuntimeError(f"不支持的 mvhd 版本: {ver}")
    return bytes(ba)


def _patch_elst_payload(payload: bytes, new_dur: int) -> bytes:
    ba = bytearray(payload)
    ver = ba[0]
    cnt = struct.unpack_from(">I", ba, 4)[0]
    if cnt != 1:
        raise RuntimeError(f"轨道包含非单条目 elst 编辑表 (cnt={cnt})，中止封装以防时间轴截断")
    if ver == 0 and new_dur > 0xFFFFFFFF:
        flags = payload[1:4]
        _seg_dur, media_time, rate = struct.unpack_from(">Iii", payload, 8)
        return bytes([1]) + flags + struct.pack(">I", 1) + struct.pack(">Qqi", int(new_dur), media_time, rate)
    if ver == 0:
        struct.pack_into(">I", ba, 8, int(new_dur))
    elif ver == 1:
        struct.pack_into(">Q", ba, 8, int(new_dur))
    else:
        raise RuntimeError(f"不支持的 elst 版本: {ver}")
    return bytes(ba)


def _patch_trak_box(trak_bytes: bytes, new_track_id: int, offset_delta: int, new_tkhd_dur: int) -> bytes:
    containers = {b"trak", b"mdia", b"minf", b"stbl", b"edts"}

    def rebuild(data: bytes) -> bytes:
        out = bytearray()
        for typ, pos, size, hdr in _read_atoms_buf(data, 0, len(data), strict=True):
            payload = data[pos + hdr : pos + size]
            if typ in containers:
                new_payload = rebuild(payload)
            elif typ == b"tkhd":
                new_payload = _patch_tkhd_payload(payload, new_track_id, new_tkhd_dur)
            elif typ == b"elst":
                new_payload = _patch_elst_payload(payload, new_tkhd_dur)
            elif typ == b"stco":
                ver_flags = payload[:4]
                count = struct.unpack(">I", payload[4:8])[0]
                offsets = list(struct.unpack(f">{count}I", payload[8 : 8 + 4 * count]))
                new_offsets = [o + offset_delta for o in offsets]
                if max(new_offsets, default=0) > 0xFFFFFFFF:
                    typ = b"co64"
                    new_payload = ver_flags + struct.pack(">I", count) + struct.pack(f">{count}Q", *new_offsets)
                else:
                    new_payload = ver_flags + struct.pack(">I", count) + struct.pack(f">{count}I", *new_offsets)
            elif typ == b"co64":
                ver_flags = payload[:4]
                count = struct.unpack(">I", payload[4:8])[0]
                offsets = list(struct.unpack(f">{count}Q", payload[8 : 8 + 8 * count]))
                new_offsets = [o + offset_delta for o in offsets]
                new_payload = ver_flags + struct.pack(">I", count) + struct.pack(f">{count}Q", *new_offsets)
            else:
                new_payload = payload
            out.extend(_pack_box(typ, new_payload))
        return bytes(out)

    return rebuild(trak_bytes)


def _extract_audio_trak_and_duration(alac_mp4_path: str) -> Tuple[bytes, int, int, bytes, float]:
    """Read ALAC temp MP4 and return (audio_mdat_bytes, amdat_pos, amdat_hdr, audio_trak_bytes, exact_mdhd_dur_s)."""
    with open(alac_mp4_path, "rb") as f:
        abuf = f.read()
    atop = _read_atoms_buf(abuf, 0, len(abuf), strict=True)
    amdat = next((a for a in atop if a[0] == b"mdat"), None)
    amoov = next((a for a in atop if a[0] == b"moov"), None)
    if not amdat or not amoov:
        raise RuntimeError("ALAC 临时音频 MP4 缺少 mdat 或 moov 盒子")
    atrak = _find_atom_buf(abuf, amoov[1] + amoov[3], amoov[1] + amoov[2], b"trak", strict=True)
    if not atrak:
        raise RuntimeError("音频封装中未找到 trak 轨道")

    # Read exact sample-rate-based duration from audio trak's mdia/mdhd (P2-3)
    mdia = _find_atom_buf(abuf, atrak[0] + atrak[2], atrak[0] + atrak[1], b"mdia", strict=True)
    if not mdia:
        raise RuntimeError("音频轨道中未找到 mdia 原子")
    mdhd = _find_atom_buf(abuf, mdia[0] + mdia[2], mdia[0] + mdia[1], b"mdhd", strict=True)
    if not mdhd:
        raise RuntimeError("音频轨道中未找到 mdhd 原子")
    _, a_ts, a_dur = _parse_mdhd_payload(abuf[mdhd[0] + mdhd[2] : mdhd[0] + mdhd[1]])
    if a_ts <= 0 or a_dur <= 0:
        raise RuntimeError("音频 mdhd 时长无效")
    audio_dur_s = a_dur / float(a_ts)

    audio_mdat_bytes = abuf[amdat[1] : amdat[1] + amdat[2]]
    audio_trak_bytes = abuf[atrak[0] : atrak[0] + atrak[1]]
    return audio_mdat_bytes, amdat[1], amdat[3], audio_trak_bytes, audio_dur_s


def _extract_trak_tables(trak_bytes: bytes) -> Dict:
    """Parse key metadata and sample tables from a single MP4 trak box."""
    trak_top = _read_atoms_buf(trak_bytes, 0, len(trak_bytes), strict=True)
    if len(trak_top) != 1 or trak_top[0][0] != b"trak":
        raise RuntimeError("无效的 trak 盒结构")
    _, tpos, tsz, thdr = trak_top[0]
    mdia = _find_atom_buf(trak_bytes, tpos + thdr, tpos + tsz, b"mdia", strict=True)
    if not mdia:
        raise RuntimeError("trak 缺少 mdia 盒子")
    mdia_s, mdia_e = mdia[0] + mdia[2], mdia[0] + mdia[1]
    mdhd = _find_atom_buf(trak_bytes, mdia_s, mdia_e, b"mdhd", strict=True)
    hdlr = _find_atom_buf(trak_bytes, mdia_s, mdia_e, b"hdlr", strict=True)
    minf = _find_atom_buf(trak_bytes, mdia_s, mdia_e, b"minf", strict=True)
    if not mdhd or not hdlr or not minf:
        raise RuntimeError("mdia 缺少 mdhd/hdlr/minf 盒子")
    _, mdhd_ts, mdhd_dur = _parse_mdhd_payload(trak_bytes[mdhd[0] + mdhd[2] : mdhd[0] + mdhd[1]])
    hdlr_type = trak_bytes[hdlr[0] + hdlr[2] + 8 : hdlr[0] + hdlr[2] + 12]

    stbl = _find_atom_buf(trak_bytes, minf[0] + minf[2], minf[0] + minf[1], b"stbl", strict=True)
    if not stbl:
        raise RuntimeError("minf 缺少 stbl 盒子")
    stbl_children = {}
    for typ, pos, size, hdr in _read_atoms_buf(trak_bytes, stbl[0] + stbl[2], stbl[0] + stbl[1], strict=True):
        stbl_children[typ] = trak_bytes[pos + hdr : pos + size]

    if b"stsd" not in stbl_children or b"stts" not in stbl_children or b"stsc" not in stbl_children or b"stsz" not in stbl_children:
        raise RuntimeError("stbl 缺少必需子表（stsd/stts/stsc/stsz）")

    # stts
    pl = stbl_children[b"stts"]
    cnt = struct.unpack_from(">I", pl, 4)[0]
    stts = [struct.unpack_from(">II", pl, 8 + i * 8) for i in range(cnt)]

    # ctts (optional)
    ctts = None
    ctts_ver = 0
    if b"ctts" in stbl_children:
        pl = stbl_children[b"ctts"]
        ctts_ver = pl[0]
        cnt = struct.unpack_from(">I", pl, 4)[0]
        fmt = ">Ii" if ctts_ver == 1 else ">II"
        ctts = [struct.unpack_from(fmt, pl, 8 + i * 8) for i in range(cnt)]

    # stss (optional)
    stss = None
    if b"stss" in stbl_children:
        pl = stbl_children[b"stss"]
        cnt = struct.unpack_from(">I", pl, 4)[0]
        stss = list(struct.unpack_from(f">{cnt}I", pl, 8))

    # stsc
    pl = stbl_children[b"stsc"]
    cnt = struct.unpack_from(">I", pl, 4)[0]
    stsc = [struct.unpack_from(">III", pl, 8 + i * 12) for i in range(cnt)]

    # stsz
    pl = stbl_children[b"stsz"]
    fixed_sz, sample_cnt = struct.unpack_from(">II", pl, 4)
    if fixed_sz == 0:
        sample_sizes = list(struct.unpack_from(f">{sample_cnt}I", pl, 12))
    else:
        sample_sizes = None

    # stco or co64
    if b"stco" in stbl_children:
        pl = stbl_children[b"stco"]
        cnt = struct.unpack_from(">I", pl, 4)[0]
        chunk_offsets = list(struct.unpack_from(f">{cnt}I", pl, 8))
    elif b"co64" in stbl_children:
        pl = stbl_children[b"co64"]
        cnt = struct.unpack_from(">I", pl, 4)[0]
        chunk_offsets = list(struct.unpack_from(f">{cnt}Q", pl, 8))
    else:
        raise RuntimeError("stbl 缺少 stco/co64 块偏移表")

    return {
        "trak_bytes": trak_bytes,
        "hdlr_type": hdlr_type,
        "mdhd_ts": mdhd_ts,
        "mdhd_dur": mdhd_dur,
        "stsd": stbl_children[b"stsd"],
        "stts": stts,
        "ctts": ctts,
        "ctts_ver": ctts_ver,
        "stss": stss,
        "stsc": stsc,
        "fixed_sz": fixed_sz,
        "sample_cnt": sample_cnt,
        "sample_sizes": sample_sizes,
        "chunk_offsets": chunk_offsets,
    }


def _merge_trak_boxes(
    seg_tables: List[Dict],
    chunk_deltas: List[int],
    mdat_ranges: List[Tuple[int, int]],
    base_mvhd_ts: int,
) -> Tuple[bytes, int]:
    """
    Merge corresponding trak boxes from multiple sequential DJI MP4 segments.
    Returns (merged_trak_bytes, total_duration_in_base_mvhd_ts).
    """
    t0 = seg_tables[0]
    mdhd_ts = t0["mdhd_ts"]
    for idx, t in enumerate(seg_tables[1:], start=1):
        if t["hdlr_type"] != t0["hdlr_type"]:
            raise RuntimeError(f"第 {idx+1} 段视频轨道类型不一致，无法无损合并")
        if t["mdhd_ts"] != mdhd_ts:
            raise RuntimeError(f"第 {idx+1} 段视频轨道时间基不一致 ({t['mdhd_ts']} != {mdhd_ts})，无法无损合并")
        if t["stsd"] != t0["stsd"]:
            raise RuntimeError(f"第 {idx+1} 段视频编码参数 (stsd) 与首段不同，无法无损合并")
        if (t["ctts"] is None) != (t0["ctts"] is None):
            raise RuntimeError(f"第 {idx+1} 段视频 ctts 结构与首段不一致，无法无损合并")
        if (t["stss"] is None) != (t0["stss"] is None):
            raise RuntimeError(f"第 {idx+1} 段视频关键帧表结构与首段不一致，无法无损合并")

    # Merge stts with run-length coalescing
    merged_stts: List[Tuple[int, int]] = []
    for t in seg_tables:
        for sc, sd in t["stts"]:
            if merged_stts and merged_stts[-1][1] == sd:
                merged_stts[-1] = (merged_stts[-1][0] + sc, sd)
            else:
                merged_stts.append((sc, sd))

    # Merge ctts if present
    merged_ctts = None
    if t0["ctts"] is not None:
        merged_ctts = []
        for t in seg_tables:
            for sc, off in t["ctts"]:
                if merged_ctts and merged_ctts[-1][1] == off:
                    merged_ctts[-1] = (merged_ctts[-1][0] + sc, off)
                else:
                    merged_ctts.append((sc, off))

    # Merge stsz, stss, stsc, chunk offsets
    all_fixed = all(t["fixed_sz"] > 0 and t["fixed_sz"] == t0["fixed_sz"] for t in seg_tables)
    merged_sample_cnt = sum(t["sample_cnt"] for t in seg_tables)
    if all_fixed:
        merged_fixed_sz = t0["fixed_sz"]
        merged_sample_sizes = None
    else:
        merged_fixed_sz = 0
        merged_sample_sizes = []
        for t in seg_tables:
            if t["sample_sizes"] is not None:
                merged_sample_sizes.extend(t["sample_sizes"])
            else:
                merged_sample_sizes.extend([t["fixed_sz"]] * t["sample_cnt"])

    merged_stss = [] if t0["stss"] is not None else None
    merged_stsc: List[Tuple[int, int, int]] = []
    merged_offsets: List[int] = []

    sample_acc = 0
    chunk_acc = 0
    for seg_i, t in enumerate(seg_tables):
        if merged_stss is not None:
            merged_stss.extend([s + sample_acc for s in t["stss"]])

        for first_chunk, spc, sdi in t["stsc"]:
            fc_new = first_chunk + chunk_acc
            if merged_stsc and merged_stsc[-1][1] == spc and merged_stsc[-1][2] == sdi:
                continue
            merged_stsc.append((fc_new, spc, sdi))

        delta = chunk_deltas[seg_i]
        m_start, m_end = mdat_ranges[seg_i]
        for off in t["chunk_offsets"]:
            if not (m_start <= off < m_end):
                raise RuntimeError(
                    f"第 {seg_i+1} 段存在指向 mdat 之外的 chunk 偏移 ({off} not in [{m_start}, {m_end}))，中止合并"
                )
            merged_offsets.append(off + delta)

        sample_acc += t["sample_cnt"]
        chunk_acc += len(t["chunk_offsets"])

    total_media_dur = sum(t["mdhd_dur"] for t in seg_tables)
    total_mvhd_dur = int(round(total_media_dur * base_mvhd_ts / float(mdhd_ts)))

    # Build new stbl atom payloads
    stts_pl = b"\x00\x00\x00\x00" + struct.pack(">I", len(merged_stts)) + b"".join(
        struct.pack(">II", c, d) for c, d in merged_stts
    )
    ctts_pl = None
    if merged_ctts is not None:
        cver = t0["ctts_ver"]
        cfmt = ">Ii" if cver == 1 else ">II"
        ctts_pl = bytes([cver, 0, 0, 0]) + struct.pack(">I", len(merged_ctts)) + b"".join(
            struct.pack(cfmt, c, o) for c, o in merged_ctts
        )
    stss_pl = (
        b"\x00\x00\x00\x00" + struct.pack(">I", len(merged_stss)) + struct.pack(f">{len(merged_stss)}I", *merged_stss)
        if merged_stss is not None
        else None
    )
    stsc_pl = b"\x00\x00\x00\x00" + struct.pack(">I", len(merged_stsc)) + b"".join(
        struct.pack(">III", fc, spc, sdi) for fc, spc, sdi in merged_stsc
    )
    if merged_fixed_sz > 0:
        stsz_pl = b"\x00\x00\x00\x00" + struct.pack(">II", merged_fixed_sz, merged_sample_cnt)
    else:
        stsz_pl = (
            b"\x00\x00\x00\x00"
            + struct.pack(">II", 0, merged_sample_cnt)
            + struct.pack(f">{len(merged_sample_sizes)}I", *merged_sample_sizes)
        )

    use_co64 = max(merged_offsets, default=0) > 0xFFFFFFFF
    if use_co64:
        chunk_box_typ = b"co64"
        chunk_box_pl = b"\x00\x00\x00\x00" + struct.pack(">I", len(merged_offsets)) + struct.pack(
            f">{len(merged_offsets)}Q", *merged_offsets
        )
    else:
        chunk_box_typ = b"stco"
        chunk_box_pl = b"\x00\x00\x00\x00" + struct.pack(">I", len(merged_offsets)) + struct.pack(
            f">{len(merged_offsets)}I", *merged_offsets
        )

    containers = {b"trak", b"mdia", b"minf", b"stbl", b"edts"}

    def rebuild(data: bytes) -> bytes:
        out = bytearray()
        for typ, pos, size, hdr in _read_atoms_buf(data, 0, len(data), strict=True):
            payload = data[pos + hdr : pos + size]
            if typ in containers:
                new_payload = rebuild(payload)
            elif typ == b"tkhd":
                new_payload = _patch_tkhd_payload(payload, None, total_mvhd_dur)
            elif typ == b"mdhd":
                new_payload = _patch_mdhd_payload(payload, total_media_dur)
            elif typ == b"elst":
                new_payload = _patch_elst_payload(payload, total_mvhd_dur)
            elif typ == b"stts":
                new_payload = stts_pl
            elif typ == b"ctts" and ctts_pl is not None:
                new_payload = ctts_pl
            elif typ == b"stss" and stss_pl is not None:
                new_payload = stss_pl
            elif typ == b"stsc":
                new_payload = stsc_pl
            elif typ == b"stsz":
                new_payload = stsz_pl
            elif typ in (b"stco", b"co64"):
                typ = chunk_box_typ
                new_payload = chunk_box_pl
            else:
                new_payload = payload
            out.extend(_pack_box(typ, new_payload))
        return bytes(out)

    return rebuild(t0["trak_bytes"]), total_mvhd_dur


def merge_and_inject_alac_into_dji_mp4(
    orig_mp4_paths: Sequence[str],
    alac_mp4_path: Optional[str],
    out_mp4_path: str,
    progress_cb: Optional[Callable[[float], None]] = None,
) -> Dict:
    """
    Single-pass bit-exact MP4 box-level merger + lossless ALAC injector for 1 or more DJI O3/O4 split MP4s.
    Supports >4GB outputs seamlessly via multi-mdat layout and automatic co64 chunk tables,
    while preserving 100% of original video bitstreams, djmd/dbgi gyro tracks, and udta/meta calibration atoms.
    """
    paths = _normalize_mp4_paths(orig_mp4_paths)
    out_abs = os.path.abspath(out_mp4_path).lower()
    for p in paths:
        if os.path.abspath(p).lower() == out_abs:
            raise RuntimeError("禁止覆盖原始视频文件，输出路径必须与原文件不同")

    if len(paths) == 1 and alac_mp4_path is not None:
        return inject_alac_into_dji_mp4(paths[0], alac_mp4_path, out_mp4_path, progress_cb=progress_cb)

    # Parse every segment's top layout and full moov strictly
    seg_infos = []
    seg_moovs = []
    seg_traks_list: List[List[Dict]] = []
    copy_plan = []  # list of (src_path, src_start, copy_len)
    chunk_deltas: List[int] = []
    mdat_ranges: List[Tuple[int, int]] = []
    cur_out_pos = 0

    for idx, p in enumerate(paths):
        info = read_mp4_mvhd(p)
        if not info["moov_at_end"]:
            raise RuntimeError(
                f"第 {idx+1} 段 MP4 ({os.path.basename(p)}) 的 moov 盒子不在文件末尾（可能已被重封装），请使用大疆原片"
            )
        _, moov_pos, moov_size, moov_hdr = info["top_boxes"][-1]
        with open(p, "rb") as f:
            f.seek(moov_pos)
            moov_bytes = f.read(moov_size)
        if len(moov_bytes) != moov_size:
            raise RuntimeError(f"读取第 {idx+1} 段 MP4 的 moov 盒子不完整")

        mdats = [b for b in info["top_boxes"] if b[0] == "mdat"]
        if len(mdats) != 1:
            raise RuntimeError(f"第 {idx+1} 段 MP4 包含 {len(mdats)} 个 mdat 盒子（期望 1 个），不支持直接拼接")
        _, mdat_pos, mdat_size, mdat_hdr = mdats[0]
        mdat_ranges.append((mdat_pos + mdat_hdr, mdat_pos + mdat_size))

        if idx == 0:
            # Copy [0 .. moov_pos) verbatim (ftyp + free + mdat_0)
            copy_plan.append((p, 0, moov_pos))
            chunk_deltas.append(0)
            cur_out_pos += moov_pos
        else:
            # Append full mdat_i box verbatim right after previous mdat
            copy_plan.append((p, mdat_pos, mdat_size))
            chunk_deltas.append(cur_out_pos - mdat_pos)
            cur_out_pos += mdat_size

        children = _read_atoms_buf(moov_bytes, moov_hdr, len(moov_bytes), strict=True)
        traks = [_extract_trak_tables(moov_bytes[pos : pos + size]) for typ, pos, size, _ in children if typ == b"trak"]
        if not traks:
            raise RuntimeError(f"第 {idx+1} 段 MP4 未包含任何轨道")
        if idx > 0 and len(traks) != len(seg_traks_list[0]):
            raise RuntimeError(f"第 {idx+1} 段 MP4 轨道数与首段不一致 ({len(traks)} != {len(seg_traks_list[0])})")

        seg_infos.append(info)
        seg_moovs.append((moov_bytes, moov_hdr, children))
        seg_traks_list.append(traks)

    # First segment moov forms base structure (mvhd timescale, udta, meta)
    moov0_bytes, _, moov0_children = seg_moovs[0]
    mvhd0_entry = next((c for c in moov0_children if c[0] == b"mvhd"), None)
    if not mvhd0_entry:
        raise RuntimeError("首段 MP4 缺少 mvhd 原子")
    mvhd0_pl = moov0_bytes[mvhd0_entry[1] + mvhd0_entry[3] : mvhd0_entry[1] + mvhd0_entry[2]]
    mvhd0_parsed = _parse_mvhd_payload(mvhd0_pl)
    base_ts = mvhd0_parsed["timescale"]

    # Merge each track across segments
    merged_traks = []
    max_trak_dur_mvhd = 0
    for t_idx in range(len(seg_traks_list[0])):
        per_seg = [st[t_idx] for st in seg_traks_list]
        m_trak, m_dur = _merge_trak_boxes(per_seg, chunk_deltas, mdat_ranges, base_ts)
        merged_traks.append(m_trak)
        if m_dur > max_trak_dur_mvhd:
            max_trak_dur_mvhd = m_dur

    # Optional ALAC audio track
    audio_mdat_bytes = b""
    patched_audio_trak = None
    new_track_id = None
    old_next_id = mvhd0_parsed["next_track_id"]
    if alac_mp4_path is not None:
        audio_mdat_bytes, amdat_pos, _, audio_trak_bytes, audio_dur_s = _extract_audio_trak_and_duration(alac_mp4_path)
        audio_offset_delta = cur_out_pos - amdat_pos
        new_tkhd_dur = int(round(audio_dur_s * base_ts))
        new_track_id = max(old_next_id, len(merged_traks) + 1)
        patched_audio_trak = _patch_trak_box(audio_trak_bytes, new_track_id, audio_offset_delta, new_tkhd_dur)
        next_track_id_out = new_track_id + 1
    else:
        next_track_id_out = old_next_id

    new_mvhd_pl = _patch_mvhd_payload(mvhd0_pl, max_trak_dur_mvhd, next_track_id_out)

    # Rebuild merged moov: mvhd + merged video/djmd/dbgi traks + [audio trak] + orig udta/meta/other
    new_moov_body = bytearray()
    traks_written = False
    for typ, pos, size, _ in moov0_children:
        if typ == b"mvhd":
            new_moov_body.extend(_pack_box(b"mvhd", new_mvhd_pl))
        elif typ == b"trak":
            if not traks_written:
                for mt in merged_traks:
                    new_moov_body.extend(mt)
                if patched_audio_trak is not None:
                    new_moov_body.extend(patched_audio_trak)
                traks_written = True
        else:
            if not traks_written and typ in (b"udta", b"meta"):
                for mt in merged_traks:
                    new_moov_body.extend(mt)
                if patched_audio_trak is not None:
                    new_moov_body.extend(patched_audio_trak)
                traks_written = True
            new_moov_body.extend(moov0_bytes[pos : pos + size])
    if not traks_written:
        for mt in merged_traks:
            new_moov_body.extend(mt)
        if patched_audio_trak is not None:
            new_moov_body.extend(patched_audio_trak)

    new_moov = _pack_box(b"moov", bytes(new_moov_body))

    os.makedirs(os.path.dirname(os.path.abspath(out_mp4_path)), exist_ok=True)
    tmp_out = out_mp4_path + ".tmp"
    total_copy_bytes = sum(clen for _, _, clen in copy_plan)
    copied = 0
    chunk_sz = 8 * 1024 * 1024
    try:
        with open(tmp_out, "wb") as fout:
            for src_path, src_start, copy_len in copy_plan:
                with open(src_path, "rb") as fin:
                    fin.seek(src_start)
                    rem = copy_len
                    while rem > 0:
                        buf = fin.read(min(chunk_sz, rem))
                        if not buf:
                            break
                        fout.write(buf)
                        rem -= len(buf)
                        copied += len(buf)
                        if progress_cb and total_copy_bytes > 0:
                            progress_cb(min(0.95, copied / float(total_copy_bytes)))
                    if rem != 0:
                        raise IOError(f"源文件读取不完整（可能被截断或外接磁盘断开）: {os.path.basename(src_path)}")
            if audio_mdat_bytes:
                fout.write(audio_mdat_bytes)
            fout.write(new_moov)
        os.replace(tmp_out, out_mp4_path)
        if progress_cb:
            progress_cb(1.0)
    except Exception:
        if os.path.exists(tmp_out):
            try:
                os.remove(tmp_out)
            except OSError:
                pass
        raise

    return {
        "output_path": out_mp4_path,
        "output_size": os.path.getsize(out_mp4_path),
        "orig_size": sum(os.path.getsize(p) for p in paths),
        "segment_count": len(paths),
        "audio_track_id": new_track_id,
        "video_duration_s": max_trak_dur_mvhd / float(base_ts),
    }


def inject_alac_into_dji_mp4(
    orig_mp4_path: str,
    alac_mp4_path: str,
    out_mp4_path: str,
    progress_cb: Optional[Callable[[float], None]] = None,
) -> Dict:
    """
    Bit-exact box-level injection of ALAC lossless audio track into original DJI O3/O4 MP4.
    Preserves 100% original video mdat, djmd/dbgi gyro streams, and udta/meta camera calibration atoms.
    """
    if os.path.abspath(orig_mp4_path).lower() == os.path.abspath(out_mp4_path).lower():
        raise RuntimeError("禁止覆盖原始视频文件，输出路径必须与原文件不同")

    info = read_mp4_mvhd(orig_mp4_path)
    if not info["moov_at_end"]:
        raise RuntimeError(
            "该 MP4 的 moov 盒子不在文件末尾（可能已被剪辑软件重封装），请使用大疆天空端原始录制的 MP4 文件"
        )

    _, moov_pos, moov_size, moov_hdr = info["top_boxes"][-1]
    with open(orig_mp4_path, "rb") as f:
        f.seek(moov_pos)
        orig_moov = f.read(moov_size)
    if len(orig_moov) != moov_size:
        raise RuntimeError("原片 MP4 的 moov 盒子读取不完整（文件可能被截断）")

    audio_mdat_bytes, amdat_pos, _, audio_trak_bytes, audio_dur_s = _extract_audio_trak_and_duration(alac_mp4_path)
    offset_delta = moov_pos - amdat_pos

    orig_moov_children = _read_atoms_buf(orig_moov, moov_hdr, len(orig_moov), strict=True)
    mvhd_entry = next((c for c in orig_moov_children if c[0] == b"mvhd"), None)
    if not mvhd_entry:
        raise RuntimeError("原片 MP4 缺少 mvhd 原子")
    mvhd_pl_orig = orig_moov[mvhd_entry[1] + mvhd_entry[3] : mvhd_entry[1] + mvhd_entry[2]]
    mvhd_parsed = _parse_mvhd_payload(mvhd_pl_orig)
    orig_ts = mvhd_parsed["timescale"]
    new_tkhd_dur = int(round(audio_dur_s * orig_ts))
    new_track_id = max(mvhd_parsed["next_track_id"], 4)
    mvhd_pl = _patch_mvhd_payload(mvhd_pl_orig, None, new_track_id + 1)

    patched_audio_trak = _patch_trak_box(audio_trak_bytes, new_track_id, offset_delta, new_tkhd_dur)

    new_moov_body = bytearray()
    inserted = False
    for typ, pos, size, _ in orig_moov_children:
        if typ == b"mvhd":
            new_moov_body.extend(_pack_box(b"mvhd", mvhd_pl))
        else:
            if not inserted and typ in (b"udta", b"meta"):
                new_moov_body.extend(patched_audio_trak)
                inserted = True
            new_moov_body.extend(orig_moov[pos : pos + size])
    if not inserted:
        new_moov_body.extend(patched_audio_trak)

    new_moov = _pack_box(b"moov", bytes(new_moov_body))

    os.makedirs(os.path.dirname(os.path.abspath(out_mp4_path)), exist_ok=True)
    tmp_out = out_mp4_path + ".tmp"
    copied = 0
    chunk_sz = 8 * 1024 * 1024
    try:
        with open(orig_mp4_path, "rb") as fin, open(tmp_out, "wb") as fout:
            rem = moov_pos
            while rem > 0:
                buf = fin.read(min(chunk_sz, rem))
                if not buf:
                    break
                fout.write(buf)
                rem -= len(buf)
                copied += len(buf)
                if progress_cb and moov_pos > 0:
                    progress_cb(min(0.95, copied / float(moov_pos)))
            if rem != 0:
                raise IOError("原片读取不完整（文件可能被截断或存储设备异常断开）")
            fout.write(audio_mdat_bytes)
            fout.write(new_moov)
        os.replace(tmp_out, out_mp4_path)
        if progress_cb:
            progress_cb(1.0)
    except Exception:
        if os.path.exists(tmp_out):
            try:
                os.remove(tmp_out)
            except OSError:
                pass
        raise

    return {
        "output_path": out_mp4_path,
        "output_size": os.path.getsize(out_mp4_path),
        "orig_size": os.path.getsize(orig_mp4_path),
        "segment_count": 1,
        "audio_track_id": new_track_id,
        "video_duration_s": info["mvhd"]["duration_s"],
    }


def mux_aligned_audio(
    mp4_path: Union[str, Sequence[str]],
    audio_path: str,
    out_mp4_path: str,
    offset_s: float,
    log_cb: Optional[Callable[[str], None]] = None,
    progress_cb: Optional[Callable[[float], None]] = None,
    min_coverage_ratio: float = 0.5,
) -> Dict:
    """High-level helper: slice audio at offset_s, encode lossless ALAC, and box-merge/inject into 1 or more DJI MP4s."""
    def emit(msg: str):
        if log_cb:
            log_cb(msg)

    mp4_paths = _normalize_mp4_paths(mp4_path)
    target_dur = sum(_read_video_track_exact_duration_s(p) for p in mp4_paths)
    if target_dur <= 0:
        raise RuntimeError("无法读取原片 MP4 精确时长")

    with tempfile.TemporaryDirectory(prefix="fpv_mux_") as tmp_dir:
        emit(f"正在精确切片音频（偏移 {offset_s*1000:+.1f} ms，对齐视频 {target_dur:.3f}s）并封装无损 ALAC...")
        _, alac_mp4 = slice_and_encode_alac(
            audio_path,
            offset_s,
            target_dur,
            tmp_dir,
            min_coverage_ratio=min_coverage_ratio,
            log_cb=log_cb,
        )
        if len(mp4_paths) > 1:
            emit(
                f"正在执行 {len(mp4_paths)} 段大疆原片盒级无损合并与注音（一次直出 >4GB，原视频与 djmd 陀螺仪逐字节保留）..."
            )
            res = merge_and_inject_alac_into_dji_mp4(mp4_paths, alac_mp4, out_mp4_path, progress_cb=progress_cb)
        else:
            emit("正在执行 MP4 盒级无损注音（原视频与大疆陀螺仪逐字节零损保留）...")
            res = inject_alac_into_dji_mp4(mp4_paths[0], alac_mp4, out_mp4_path, progress_cb=progress_cb)
        emit(f"合并完成 -> {os.path.basename(out_mp4_path)} ({res['output_size']/1048576:.1f} MB)")
        return res
