from collections import OrderedDict
import copy
import datetime
import hashlib
import json
import math
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import parse_qs, urlparse

try:
    import numpy as np
except ImportError:
    print(
        "[启动失败] 未检测到 NumPy 运行库。请执行 `pip install numpy` 后再启动 FPV Audio Mux。",
        file=sys.stderr,
        flush=True,
    )
    sys.exit(1)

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
    DRONE_PRESETS,
    SOUND_PROFILES,
    find_active_flight_start,
    get_audio_presets_schema,
    parse_flylog_ext,
    resolve_tuning,
    synthesize_from_bbl,
    synthesize_from_flylog,
)
from bbl_parser import parse_bbl

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(BASE_DIR, "web")
CACHE_DIR = os.path.join(BASE_DIR, ".cache")
PREVIEW_DIR = os.path.join(CACHE_DIR, "previews")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(PREVIEW_DIR, exist_ok=True)

ENGINE_CACHE_VERSION = "v4.5.2"
MAX_STORED_JOBS = 20
MAX_PREVIEW_FILES = 10
MAX_JSON_BODY_BYTES = 1 * 1024 * 1024  # 1 MiB
FIXED_RESPONSE_COMP_MS = 12.0

JOBS: Dict[str, Dict] = {}
JOBS_LOCK = threading.Lock()
TK_LOCK = threading.Lock()
RENDER_LOCK = threading.Lock()
PIPELINE_LOCK = RENDER_LOCK  # Backwards-compatible alias
_RENDER_STATE = {"owner": ""}

# Bounded in-memory LRU caches to speed up iterative slider previewing
_MEM_CACHE_LOCK = threading.Lock()
_PARSED_BBL_CACHE: "OrderedDict[Tuple, Any]" = OrderedDict()
_PARSED_LOG_CACHE: "OrderedDict[Tuple, Any]" = OrderedDict()
_LOG_ALIGN_CACHE: "OrderedDict[Tuple, Dict]" = OrderedDict()
_MAX_MEM_CACHE = 4


class BadRequestError(Exception):
    """Raised when client payload or query parameters fail validation (HTTP 400)."""


def _fmt_exc(e: Exception) -> str:
    msg = str(e).strip()
    if isinstance(e, (RuntimeError, BadRequestError)) and msg:
        return msg
    if msg:
        return f"{type(e).__name__}: {msg}"
    return type(e).__name__


def _file_sig(path: str) -> Tuple[str, int, int]:
    st = os.stat(path)
    return (os.path.normcase(os.path.abspath(path)), int(st.st_size), int(st.st_mtime_ns))


def _lru_get(cache: OrderedDict, key: Tuple):
    with _MEM_CACHE_LOCK:
        val = cache.get(key)
        if val is not None:
            cache.move_to_end(key)
        return val


def _lru_put(cache: OrderedDict, key: Tuple, val: Any):
    with _MEM_CACHE_LOCK:
        cache[key] = val
        cache.move_to_end(key)
        while len(cache) > _MAX_MEM_CACHE:
            cache.popitem(last=False)


def _get_cached_bbl(bbl_path: str):
    key = _file_sig(bbl_path)
    cached = _lru_get(_PARSED_BBL_CACHE, key)
    if cached is not None:
        return cached
    data = parse_bbl(bbl_path)
    _lru_put(_PARSED_BBL_CACHE, key, data)
    return data


def _get_cached_log(log_path: str) -> Dict:
    key = _file_sig(log_path)
    cached = _lru_get(_PARSED_LOG_CACHE, key)
    if cached is not None:
        return cached
    data = parse_flylog_ext(log_path)
    _lru_put(_PARSED_LOG_CACHE, key, data)
    return data


def _get_cached_log_o4_align(mp4_paths: Sequence[str], log_path: str) -> Dict:
    key = (tuple(_file_sig(p) for p in mp4_paths), _file_sig(log_path), FIXED_RESPONSE_COMP_MS)
    cached = _lru_get(_LOG_ALIGN_CACHE, key)
    if cached is not None:
        return cached
    al = align_flylog_to_o4(
        list(mp4_paths),
        log_path,
        CACHE_DIR,
        response_comp_ms=FIXED_RESPONSE_COMP_MS,
        return_o4_omega=True,
    )
    _lru_put(_LOG_ALIGN_CACHE, key, al)
    return al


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
    # Matches YYYYMMDD_HHMMSS_FPV.log, YYYYMMDD_HHMMSS_01_FPV.log, and legacy YYYYMMDD_HHMMSS_FLY.log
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


def _hungarian_min_cost(cost: List[List[float]]) -> List[int]:
    """
    Pure-Python O(N^3) Hungarian algorithm for minimum-cost rectangular assignment (n_rows <= n_cols).
    Returns a list `row_to_col` of length n_rows (0-indexed column assigned to each row).
    """
    n_rows = len(cost)
    if n_rows == 0:
        return []
    n_cols = len(cost[0])
    u = [0.0] * (n_rows + 1)
    v = [0.0] * (n_cols + 1)
    p = [0] * (n_cols + 1)
    way = [0] * (n_cols + 1)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (n_cols + 1)
        used = [False] * (n_cols + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            row_i0 = cost[i0 - 1]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = row_i0[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_to_col = [-1] * n_rows
    for j in range(1, n_cols + 1):
        if p[j] != 0:
            row_to_col[p[j] - 1] = j - 1
    return row_to_col


def pair_globally_optimal(
    videos: List[Dict],
    candidates: List[Dict],
    max_dur_diff: float = 25.0,
) -> Dict[int, Tuple[Dict, float, float, bool]]:
    """
    True globally optimal bipartite matching via Hungarian algorithm with per-video unmatched dummy slots.
    Returns {video_idx: (candidate, dur_diff, ts_diff, is_confident)}.
    """
    n_v = len(videos)
    n_c = len(candidates)
    if n_v == 0 or n_c == 0:
        return {}

    UNMATCHED_COST = 15000.0
    FORBIDDEN_COST = 1e8

    # Columns: [0 .. n_c-1] real candidates, [n_c .. n_c+n_v-1] per-video "unmatched" dummy columns
    n_cols = n_c + n_v
    cost_mat: List[List[float]] = [[FORBIDDEN_COST] * n_cols for _ in range(n_v)]
    meta_mat: Dict[Tuple[int, int], Tuple[float, float]] = {}

    for vi_idx, v in enumerate(videos):
        v_dur = max(0.5, float(v.get("duration_s", 0.0)))
        v_ts = float(v.get("start_ts") or 0.0)
        # Dummy unmatched option for this video
        cost_mat[vi_idx][n_c + vi_idx] = UNMATCHED_COST

        for ci_idx, c in enumerate(candidates):
            cdur = c.get("duration_s")
            ts_diff = abs(float(c.get("start_ts") or 0.0) - v_ts)
            if cdur is None:
                if ts_diff > 120.0:
                    continue
                dur_diff = 999.0
                score = 12000.0 + ts_diff * 5.0
            else:
                dur_diff = abs(float(cdur) - v_dur)
                cov_ratio = min(float(cdur), v_dur) / v_dur
                if dur_diff > max_dur_diff:
                    if not (float(cdur) < v_dur and ts_diff <= 90.0 and cov_ratio >= 0.5):
                        continue
                # Convex duration-diff penalty ensures Hungarian avoids extreme mismatches (0+40 worse than 20+20)
                score = (
                    dur_diff * 12.0
                    + (dur_diff * dur_diff) * 0.4
                    + min(ts_diff, 3600.0) * 0.05
                    + (1.0 - cov_ratio) * 180.0
                )
            if score < UNMATCHED_COST:
                cost_mat[vi_idx][ci_idx] = score
                meta_mat[(vi_idx, ci_idx)] = (dur_diff, ts_diff)

    assignment = _hungarian_min_cost(cost_mat)
    assigned: Dict[int, Tuple[Dict, float, float, bool]] = {}
    for vi_idx, col_idx in enumerate(assignment):
        if 0 <= col_idx < n_c and (vi_idx, col_idx) in meta_mat:
            dur_diff, ts_diff = meta_mat[(vi_idx, col_idx)]
            # Confidence checks known duration and reasonable margin
            row_scores = sorted(cost_mat[vi_idx][j] for j in range(n_c) if cost_mat[vi_idx][j] < UNMATCHED_COST)
            best_s = cost_mat[vi_idx][col_idx]
            second_s = row_scores[1] if len(row_scores) > 1 else UNMATCHED_COST
            ambiguous = (dur_diff > 3.0) and ((second_s - best_s) < 12.0)
            confident = (dur_diff < 999.0) and (not ambiguous)
            assigned[vi_idx] = (candidates[col_idx], dur_diff, ts_diff, confident)
    return assigned


def scan_folder_and_pair(folder: str) -> Dict:
    """Scan a flight footage folder, auto-group DJI 4GB splits, and globally auto-pair with BBL / EdgeTX .log."""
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
    bbl_map = pair_globally_optimal(videos, bbls, max_dur_diff=20.0)
    log_map = pair_globally_optimal(videos, logs, max_dur_diff=20.0)

    pairs = []
    for vi_idx, v in enumerate(videos):
        b_hit = bbl_map.get(vi_idx)
        l_hit = log_map.get(vi_idx)

        note_parts = []
        if v.get("is_merged"):
            note_parts.append(f"自动合并 {len(v['segments'])} 段")
        if b_hit:
            if b_hit[1] >= 999.0:
                note_parts.append("BBL 时长未知(待核对)")
            else:
                tag = "待确认" if not b_hit[3] else ""
                note_parts.append(f"BBL 时长差 {b_hit[1]:.2f}s{(' ' + tag) if tag else ''}")
        if l_hit:
            if l_hit[1] >= 999.0:
                note_parts.append("LOG 时长未知(待核对)")
            else:
                tag = "待确认" if not l_hit[3] else ""
                note_parts.append(f"LOG 时长差 {l_hit[1]:.2f}s{(' ' + tag) if tag else ''}")

        b_confident = bool(b_hit and b_hit[3])
        l_confident = bool(l_hit and l_hit[3])
        default_checked = b_confident or l_confident
        pairs.append(
            {
                "video": v,
                "bbl": b_hit[0] if b_hit else None,
                "log": l_hit[0] if l_hit else None,
                "bbl_confident": b_confident,
                "log_confident": l_confident,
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


_PREVIEW_FILE_RE = re.compile(r"^preview_[0-9a-f]{8,32}\.wav$")


def _prune_old_previews(protect_path: Optional[str] = None):
    prot_norm = os.path.normcase(os.path.abspath(protect_path)) if protect_path else None
    try:
        files = []
        for e in os.scandir(PREVIEW_DIR):
            if not e.is_file():
                continue
            # Only clean completed preview WAVs created by this app; never touch *.writing.wav
            if not _PREVIEW_FILE_RE.fullmatch(e.name):
                continue
            if prot_norm and os.path.normcase(os.path.abspath(e.path)) == prot_norm:
                continue
            try:
                files.append((e.stat().st_mtime, e.path))
            except OSError:
                continue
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
        paths = [str(p).strip() for p in raw_list if isinstance(p, str) and p.strip()]
    else:
        single = item.get("mp4_path")
        paths = [single.strip()] if isinstance(single, str) and single.strip() else []
    seen = set()
    unique = []
    for p in paths:
        k = os.path.normcase(os.path.abspath(p))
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
    metas = []
    for p in mp4_paths:
        if not os.path.isfile(p):
            raise RuntimeError(f"第 {item_idx + 1} 项视频文件不存在: {p}")
        vi = probe_video_info(p)
        if not vi.get("has_djmd"):
            raise RuntimeError(
                f"源视频不含 DJI djmd 陀螺仪轨（非未增稳天空端原片，如眼镜录屏）: {os.path.basename(p)}"
            )
        if vi.get("has_audio"):
            raise RuntimeError(
                f"源视频已含音轨，请使用大疆天空端无声原片（勿重复选择已合成文件）: {os.path.basename(p)}"
            )
        if float(vi.get("duration_s", 0.0)) <= 0.2:
            raise RuntimeError(f"源视频时长无效或文件损坏: {os.path.basename(p)}")
        metas.append(vi)

    if len(metas) > 1:
        m0 = metas[0]
        for idx, m in enumerate(metas[1:], start=2):
            if (
                m.get("width") != m0.get("width")
                or m.get("height") != m0.get("height")
                or m.get("codec") != m0.get("codec")
                or abs(float(m.get("fps", 0)) - float(m0.get("fps", 0))) > 0.25
            ):
                raise RuntimeError(
                    f"第 {idx} 段视频参数与首段不一致（{m.get('width')}x{m.get('height')} {m.get('codec')} {m.get('fps')}fps），无法无损直出合并"
                )


def _validate_run_job_payload(body: Any) -> Dict:
    """Strictly validate /api/run-job payload BEFORE acquiring PIPELINE_LOCK."""
    if not isinstance(body, dict):
        raise BadRequestError("请求体必须是 JSON 对象")

    raw_items = body.get("items")
    if not isinstance(raw_items, list) or len(raw_items) == 0:
        raise BadRequestError("items 必须是非空数组")
    items: List[Dict] = []
    for idx, it in enumerate(raw_items):
        if not isinstance(it, dict):
            raise BadRequestError(f"items[{idx}] 必须是 JSON 对象")
        items.append(it)

    mode = body.get("mode", "bbl")
    if not isinstance(mode, str) or mode.strip().lower() not in ("bbl", "log", "both"):
        raise BadRequestError(f"不支持的处理路线: {mode!r}（仅支持 bbl / log / both）")
    mode = mode.strip().lower()

    preset = body.get("preset", "cinewhoop")
    if not isinstance(preset, str) or preset.strip().lower() not in DRONE_PRESETS:
        raise BadRequestError(f"不支持的机型预设: {preset!r}")
    preset = preset.strip().lower()

    style = body.get("style", "cinematic")
    if not isinstance(style, str) or style.strip().lower() not in SOUND_PROFILES:
        raise BadRequestError(f"不支持的听感风格: {style!r}")
    style = style.strip().lower()

    raw_tuning = body.get("tuning")
    if raw_tuning is not None and not isinstance(raw_tuning, dict):
        raise BadRequestError("tuning 必须是对象或 null")
    _, normalized_tuning = resolve_tuning(style, raw_tuning)

    keep_versions = bool(body.get("keep_versions", False))
    return {
        "items": items,
        "mode": mode,
        "preset": preset,
        "style": style,
        "tuning": normalized_tuning,
        "keep_versions": keep_versions,
    }


def _build_preview_cache_token(
    use_kind: str,
    src_sig: Tuple,
    mp4_sigs: Tuple,
    preset: str,
    style: str,
    norm_tuning: Dict[str, float],
    full_render: bool,
    eff_start: float,
    eff_clip: Optional[float],
    fusion_status: str,
) -> str:
    payload = {
        "v": ENGINE_CACHE_VERSION,
        "kind": use_kind,
        "src": src_sig,
        "mp4": mp4_sigs,
        "preset": preset,
        "style": style,
        "tun": {k: round(float(v), 4) for k, v in sorted(norm_tuning.items())},
        "full": bool(full_render),
        "st": round(float(eff_start), 3),
        "clip": round(float(eff_clip), 3) if eff_clip is not None else None,
        "fuse": fusion_status,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def _generate_preview_audio(body: Any) -> Dict:
    """Render (or serve cached) local 48 kHz Stereo preview WAV for instant browser playback."""
    t_wall0 = time.perf_counter()
    if not isinstance(body, dict):
        raise BadRequestError("试听请求体必须是 JSON 对象")

    mode_raw = body.get("mode", "bbl")
    preset_raw = body.get("preset", "cinewhoop")
    style_raw = body.get("style", "cinematic")
    if not isinstance(mode_raw, str) or not isinstance(preset_raw, str) or not isinstance(style_raw, str):
        raise BadRequestError("mode / preset / style 必须是字符串")

    mode = mode_raw.strip().lower()
    preset = preset_raw.strip().lower()
    style = style_raw.strip().lower()
    if mode not in ("bbl", "log", "both"):
        raise BadRequestError(f"不支持的试听路线: {mode}")
    if preset not in DRONE_PRESETS:
        raise BadRequestError(f"不支持的机型预设: {preset}")
    if style not in SOUND_PROFILES:
        raise BadRequestError(f"不支持的听感风格: {style}")

    raw_tuning = body.get("tuning")
    if raw_tuning is not None and not isinstance(raw_tuning, dict):
        raise BadRequestError("tuning 必须是对象或 null")
    _, norm_tuning = resolve_tuning(style, raw_tuning)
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
            fv = float(raw_start)
            if not math.isfinite(fv) or fv < 0.0:
                raise BadRequestError("试听起点秒数必须是非负有效数字")
            req_start = fv
        except ValueError:
            raise BadRequestError("试听起点秒数格式无效")

    bbl_path = body.get("bbl_path", "")
    log_path = body.get("log_path", "")
    bbl_path = bbl_path.strip() if isinstance(bbl_path, str) else ""
    log_path = log_path.strip() if isinstance(log_path, str) else ""
    mp4_paths = _extract_item_mp4_paths(body)

    # Decide preview source; in 'both' mode strictly honor explicit preview_source ('bbl' | 'log')
    pref_src = body.get("preview_source")
    pref_src = pref_src.strip().lower() if isinstance(pref_src, str) else ""
    if pref_src and pref_src not in ("bbl", "log"):
        raise BadRequestError(f"不支持的试听来源 preview_source: {pref_src}")
    use_kind = mode
    if mode == "both":
        if pref_src in ("bbl", "log"):
            use_kind = pref_src
        elif bbl_path and os.path.isfile(bbl_path):
            use_kind = "bbl"
        elif log_path and os.path.isfile(log_path):
            use_kind = "log"
        else:
            raise RuntimeError("请先选择有效的 .bbl 黑匣子或遥控器 .log 日志后再试听")

    auto_start = False
    start_clamped = False
    fusion_status = "not_applicable"
    fusion_message = ""
    cache_hit = False

    if use_kind == "bbl":
        if not bbl_path or not os.path.isfile(bbl_path):
            raise RuntimeError("请先选择有效的 .bbl 黑匣子文件")
        bbl_data = _get_cached_bbl(bbl_path)
        full_dur = float(bbl_data.duration_s)
        if full_render:
            eff_start = 0.0
            eff_clip = None
        else:
            if req_start is None:
                if getattr(bbl_data, "has_motor_data", True):
                    thr_scan = np.mean(bbl_data.motor_norm, axis=1)
                elif bbl_data.erpm is not None and getattr(bbl_data, "has_valid_rpm", False):
                    cfg_p = DRONE_PRESETS.get(preset, DRONE_PRESETS["cinewhoop"])
                    r_span = max(1.0, float(cfg_p["rpm_max"] - cfg_p["rpm_idle"]))
                    thr_scan = np.clip((np.mean(bbl_data.erpm, axis=1) - cfg_p["rpm_idle"]) / r_span, 0.0, 1.0)
                else:
                    thr_scan = np.mean(bbl_data.motor_norm, axis=1)
                eff_start = find_active_flight_start(
                    bbl_data.t_s,
                    thr_scan,
                    clip_dur,
                    gap_intervals=getattr(bbl_data, "gap_intervals", None),
                )
                auto_start = True
            else:
                max_st = max(0.0, full_dur - min(clip_dur, 1.0))
                if req_start > max_st:
                    eff_start = max(0.0, full_dur - min(clip_dur, full_dur))
                    start_clamped = True
                else:
                    eff_start = req_start
            eff_clip = clip_dur

        token = _build_preview_cache_token(
            "bbl", _file_sig(bbl_path), (), preset, style, norm_tuning, full_render, eff_start, eff_clip, fusion_status
        )
        out_wav = os.path.join(PREVIEW_DIR, f"preview_{token}.wav")
        meta_path = os.path.join(PREVIEW_DIR, f"preview_{token}.meta.json")
        if os.path.isfile(out_wav) and os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as mf:
                    res = json.load(mf)
                os.utime(out_wav, None)
                cache_hit = True
            except Exception:
                res = None
        else:
            res = None

        if res is None:
            res = synthesize_from_bbl(
                bbl_path,
                out_wav,
                preset=preset,
                style=style,
                tuning=norm_tuning,
                bbl_data=bbl_data,
                start_s=eff_start,
                clip_duration_s=eff_clip,
            )
            try:
                with open(meta_path, "w", encoding="utf-8") as mf:
                    json.dump(res, mf, ensure_ascii=False)
            except OSError:
                pass

    elif use_kind == "log":
        if not log_path or not os.path.isfile(log_path):
            raise RuntimeError("请先选择有效的遥控器 .log 日志文件")
        parsed_log = _get_cached_log(log_path)
        t_log = parsed_log["t_s"]
        full_dur = float(t_log[-1])
        if full_render:
            eff_start = 0.0
            eff_clip = None
        else:
            if req_start is None:
                thr_01 = np.clip((parsed_log["sticks"][:, 0] + 1024.0) / 2048.0, 0.0, 1.0)
                eff_start = find_active_flight_start(
                    t_log,
                    thr_01,
                    clip_dur,
                    gap_intervals=parsed_log.get("gap_intervals"),
                )
                auto_start = True
            else:
                max_st = max(0.0, full_dur - min(clip_dur, 1.0))
                if req_start > max_st:
                    eff_start = max(0.0, full_dur - min(clip_dur, full_dur))
                    start_clamped = True
                else:
                    eff_start = req_start
            eff_clip = clip_dur

        # Explicit O4 gyro fusion status (P1-12: never silently swallow alignment failure)
        o4_fusion = None
        valid_mp4s = [p for p in mp4_paths if os.path.isfile(p)]
        mp4_sigs: Tuple = ()
        if not valid_mp4s:
            fusion_status = "no_video"
            fusion_message = "未选 DJI O4 原片，当前为纯遥控器日志试听（选入 O4 原片可自动启用 2000 Hz 陀螺仪融合）"
        else:
            mp4_sigs = tuple(_file_sig(p) for p in valid_mp4s)
            try:
                al = _get_cached_log_o4_align(valid_mp4s, log_path)
                t_o4, w_o4 = al["_o4_omega"]
                R_o4 = al.get("_R_o4_to_body")
                o4_fusion = {
                    "t_o4": t_o4,
                    "w_o4": w_o4,
                    "offset_s": al["offset_s"],
                    "R_o4_to_body": R_o4,
                    "rot_confidence": al.get("rot_confidence", 0.0),
                }
                # Verify overlap inside requested preview clip
                clip_end = full_dur if eff_clip is None else min(full_dur, eff_start + eff_clip)
                ov_lo = max(eff_start - al["offset_s"], float(t_o4[0]))
                ov_hi = min(clip_end - al["offset_s"], float(t_o4[-1]))
                if (ov_hi - ov_lo) < 0.25 * max(0.5, clip_end - eff_start):
                    fusion_status = "insufficient_overlap"
                    fusion_message = "当前试听片段与 O4 视频重叠不足，已自动回退为纯遥控器日志试听"
                else:
                    fusion_status = "active"
                    fusion_message = f"已融合 O4 2000Hz 机载陀螺仪（偏移 {al['offset_ms']:+.1f} ms，坐标系置信度 {int(round(al.get('rot_confidence', 0)*100))}%）"
            except Exception as e:
                o4_fusion = None
                fusion_status = "alignment_failed"
                fusion_message = f"O4 陀螺仪对齐失败，已降级为纯遥控器日志试听（正式合并前需解决对齐）：{_fmt_exc(e)}"

        token = _build_preview_cache_token(
            "log", _file_sig(log_path), mp4_sigs, preset, style, norm_tuning, full_render, eff_start, eff_clip, fusion_status
        )
        out_wav = os.path.join(PREVIEW_DIR, f"preview_{token}.wav")
        meta_path = os.path.join(PREVIEW_DIR, f"preview_{token}.meta.json")
        if os.path.isfile(out_wav) and os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as mf:
                    res = json.load(mf)
                os.utime(out_wav, None)
                cache_hit = True
            except Exception:
                res = None
        else:
            res = None

        if res is None:
            res = synthesize_from_flylog(
                log_path,
                out_wav,
                preset=preset,
                style=style,
                tuning=norm_tuning,
                o4_fusion=o4_fusion,
                start_s=eff_start,
                clip_duration_s=eff_clip,
                parsed_log=parsed_log,
            )
            try:
                with open(meta_path, "w", encoding="utf-8") as mf:
                    json.dump(res, mf, ensure_ascii=False)
            except OSError:
                pass
    else:
        raise BadRequestError(f"不支持的试听路线: {mode}")

    _prune_old_previews(protect_path=out_wav)
    actual_start = round(float(eff_start), 2)
    actual_end = round(min(full_dur, actual_start + float(res["duration_s"])), 2)
    total_ms = int(round((time.perf_counter() - t_wall0) * 1000.0))
    return {
        "token": token,
        "audio_url": f"/api/preview-audio?token={token}",
        "source_kind": use_kind,
        "start_s": actual_start,
        "end_s": actual_end,
        "auto_start": auto_start,
        "start_clamped": start_clamped,
        "duration_s": res["duration_s"],
        "full_duration_s": round(full_dur, 2),
        "is_partial": bool((not full_render) and (full_dur > res["duration_s"] + 0.25)),
        "render_ms": 0 if cache_hit else res["render_ms"],
        "total_ms": total_ms,
        "cache_hit": cache_hit,
        "sample_rate": res["sample_rate"],
        "channels": res["channels"],
        "o4_fused": bool(res.get("o4_fused", False)),
        "fusion_status": fusion_status,
        "fusion_message": fusion_message,
        "metrics": res["metrics"],
    }


def _run_pipeline_worker(job_id: str, params: Dict):
    results = []
    failed = []
    try:
        items = params["items"]
        preset = params["preset"]
        style = params["style"]
        tuning = params["tuning"]
        mode = params["mode"]
        keep_versions = bool(params.get("keep_versions", False))
        total = len(items)

        for idx, item in enumerate(items):
            display_name = f"第 {idx+1} 项"
            try:
                mp4_paths = _extract_item_mp4_paths(item)
                bbl_path = item.get("bbl_path", "")
                log_path = item.get("log_path", "")
                bbl_path = bbl_path.strip() if isinstance(bbl_path, str) else ""
                log_path = log_path.strip() if isinstance(log_path, str) else ""

                if mp4_paths:
                    display_name = (
                        f"{os.path.basename(mp4_paths[0])} (+{len(mp4_paths)-1}段合并)"
                        if len(mp4_paths) > 1
                        else os.path.basename(mp4_paths[0])
                    )

                _validate_source_videos(mp4_paths, idx)

                primary_mp4 = mp4_paths[0]
                base_dir = os.path.dirname(os.path.abspath(primary_mp4))
                out_video_dir = os.path.join(base_dir, "output_video")
                os.makedirs(out_video_dir, exist_ok=True)
                stem = os.path.splitext(os.path.basename(primary_mp4))[0]
                if len(mp4_paths) > 1:
                    stem = f"{stem}_merged"
            except Exception as e:
                err_msg = _fmt_exc(e)
                _append_log(job_id, f"[跳过] ({idx+1}/{total}) {display_name}: {err_msg}")
                failed.append({"item": display_name, "mode": mode, "error": err_msg})
                continue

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
                _append_log(job_id, f"=== 开始处理 ({idx+1}/{total}): {display_name} [模式: {sm} | 本地物理引擎 v4.5] ===")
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
                            _update_job(job_id, current_item=f"({idx+1}/{total}) {display_name} [BBL · 解码与对齐]")
                            bbl_data = parse_bbl(bbl_path)
                            align_info = align_bbl_to_o4(
                                mp4_paths, bbl_path, CACHE_DIR, bbl_data=bbl_data, log_cb=log_cb
                            )
                            _update_job(
                                job_id,
                                current_item=f"({idx+1}/{total}) {display_name} [BBL · 合成音频]",
                                progress=round((base_pct + span_pct * 0.25) * 100, 1),
                            )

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
                            _update_job(
                                job_id,
                                current_item=f"({idx+1}/{total}) {display_name} [BBL · 无损写入]",
                                progress=round((base_pct + span_pct * 0.60) * 100, 1),
                            )

                            # 3) Bit-exact MP4 box-level ALAC injection
                            mux_res = mux_aligned_audio(
                                mp4_paths,
                                tmp_wav,
                                out_mp4,
                                align_info["offset_s"],
                                log_cb=log_cb,
                                keep_versions=keep_versions,
                                gap_intervals=getattr(bbl_data, "gap_intervals", None),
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
                                    "output_mp4": mux_res["output_path"],
                                    "overwrote_existing": bool(mux_res.get("overwrote_existing", False)),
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

                            # 1) Align stick-to-gyro first & extract O4 2000Hz gyro + body rotation
                            _update_job(job_id, current_item=f"({idx+1}/{total}) {display_name} [LOG · 对齐与坐标系校正]")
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
                            _update_job(
                                job_id,
                                current_item=f"({idx+1}/{total}) {display_name} [LOG · 合成音频]",
                                progress=round((base_pct + span_pct * 0.25) * 100, 1),
                            )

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
                            _update_job(
                                job_id,
                                current_item=f"({idx+1}/{total}) {display_name} [LOG · 无损写入]",
                                progress=round((base_pct + span_pct * 0.60) * 100, 1),
                            )

                            # 3) Bit-exact MP4 box-level ALAC injection
                            mux_res = mux_aligned_audio(
                                mp4_paths,
                                tmp_wav,
                                out_mp4,
                                align_info["offset_s"],
                                log_cb=log_cb,
                                keep_versions=keep_versions,
                                gap_intervals=align_info.get("gap_intervals"),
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
                                    "output_mp4": mux_res["output_path"],
                                    "overwrote_existing": bool(mux_res.get("overwrote_existing", False)),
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
        _RENDER_STATE["owner"] = ""
        RENDER_LOCK.release()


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
        try:
            f = open(wav_path, "rb")
        except OSError:
            self._send_json({"error": "试听音频不存在或已被清理，请重新生成"}, 404)
            return

        try:
            file_size = os.fstat(f.fileno()).st_size
            if file_size <= 0:
                self._send_json({"error": "试听音频文件为空"}, 404)
                return

            range_hdr = self.headers.get("Range")
            start = 0
            end = file_size - 1
            status = 200
            if range_hdr:
                if not range_hdr.startswith("bytes="):
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.end_headers()
                    return
                spec = range_hdr[6:].split(",", 1)[0].strip()
                if "-" not in spec:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.end_headers()
                    return
                s_part, e_part = spec.split("-", 1)
                s_part, e_part = s_part.strip(), e_part.strip()
                try:
                    if s_part == "" and e_part:
                        length = int(e_part)
                        if length <= 0:
                            raise ValueError("non-positive suffix")
                        start = max(0, file_size - length)
                        end = file_size - 1
                    elif s_part != "":
                        start = int(s_part)
                        end = int(e_part) if e_part else (file_size - 1)
                        if start < 0 or end < 0:
                            raise ValueError("negative bound")
                    else:
                        raise ValueError("empty range")
                except ValueError:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.end_headers()
                    return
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
        finally:
            f.close()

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
        raw_cl = self.headers.get("Content-Length", "0")
        try:
            cl = int(raw_cl)
        except ValueError:
            raise BadRequestError("无效的 Content-Length 请求头")
        if cl < 0 or cl > MAX_JSON_BODY_BYTES:
            raise BadRequestError(f"请求体过大或无效（最大允许 {MAX_JSON_BODY_BYTES // 1024} KB）")
        if cl == 0:
            return {}
        try:
            data = json.loads(self.rfile.read(cl).decode("utf-8"))
        except Exception as e:
            raise BadRequestError(f"JSON 解析失败: {e}")
        if not isinstance(data, dict):
            raise BadRequestError("请求体必须是 JSON 对象")
        return data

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
            env["numpy"] = getattr(np, "__version__", None)
            if not env["numpy"]:
                env["ok"] = False
                env["numpy_err"] = "未检测到 NumPy"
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
                                m["probed"] = True
                                metas.append(m)
                            except Exception as e:
                                metas.append({"path": vp, "name": os.path.basename(vp), "probed": False, "probe_err": _fmt_exc(e)})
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
                        "选择 EdgeTX 遥控器日志 (fpvmux / flylog .log)",
                        [("遥控器日志", "*.log;*.LOG"), ("所有文件", "*.*")],
                    )
                else:
                    p = _pick_dialog("file", "选择文件")
                meta = None
                if p and kind == "video" and os.path.isfile(p):
                    try:
                        meta = probe_video_info(p)
                        meta["probed"] = True
                    except Exception:
                        pass
                self._send_json({"path": p, "meta": meta})
                return

            if parsed.path == "/api/probe-videos":
                raw_paths = body.get("paths")
                if not isinstance(raw_paths, list):
                    raise BadRequestError("paths 必须是字符串数组")
                metas = []
                for vp in raw_paths[:16]:
                    if not isinstance(vp, str) or not vp.strip():
                        continue
                    vp_s = vp.strip()
                    if not os.path.isfile(vp_s):
                        metas.append({"path": vp_s, "name": os.path.basename(vp_s), "probed": False, "probe_err": "文件不存在"})
                        continue
                    try:
                        m = probe_video_info(vp_s)
                        m["start_ts"] = _parse_dji_filename_ts(m["name"]) or os.path.getmtime(vp_s)
                        m["probed"] = True
                        metas.append(m)
                    except Exception as e:
                        metas.append({"path": vp_s, "name": os.path.basename(vp_s), "probed": False, "probe_err": _fmt_exc(e)})
                self._send_json({"metas": metas})
                return

            if parsed.path == "/api/scan-folder":
                folder = body.get("folder", "")
                if not isinstance(folder, str) or not folder.strip():
                    raise BadRequestError("请提供有效的文件夹路径")
                res = scan_folder_and_pair(folder.strip())
                self._send_json(res)
                return

            if parsed.path == "/api/preview-audio":
                if not RENDER_LOCK.acquire(blocking=False):
                    msg = (
                        "当前正在执行正式无损合并任务，请等待任务完成后再试听"
                        if _RENDER_STATE["owner"] == "pipeline"
                        else "正在渲染上一次试听音频，请稍候 1~2 秒"
                    )
                    self._send_json({"error": msg}, 409)
                    return
                _RENDER_STATE["owner"] = "preview"
                try:
                    res = _generate_preview_audio(body)
                finally:
                    _RENDER_STATE["owner"] = ""
                    RENDER_LOCK.release()
                self._send_json(res)
                return

            if parsed.path == "/api/run-job":
                # P0-06: Validate payload strictly BEFORE acquiring global lock!
                params = _validate_run_job_payload(body)
                if not RENDER_LOCK.acquire(blocking=False):
                    msg = (
                        "正在完成试听渲染，请 1 秒后再点击合并"
                        if _RENDER_STATE["owner"] == "preview"
                        else "当前已有任务正在执行，请等待当前任务结束后再开始新任务"
                    )
                    self._send_json({"error": msg}, 409)
                    return
                _RENDER_STATE["owner"] = "pipeline"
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
                    th = threading.Thread(target=_run_pipeline_worker, args=(jid, params), daemon=True)
                    th.start()
                except Exception as exc:
                    _update_job(job_id=jid, status="error", error=_fmt_exc(exc))
                    _RENDER_STATE["owner"] = ""
                    RENDER_LOCK.release()
                    raise
                self._send_json({"job_id": jid})
                return

            if parsed.path == "/api/open-gyroflow":
                fp = body.get("path", "")
                fp = fp.strip() if isinstance(fp, str) else ""
                if not fp or not os.path.isfile(fp):
                    self._send_json({"error": "文件不存在"}, 400)
                    return
                gf = find_gyroflow()
                subprocess.Popen([gf, "--open", fp], creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))
                self._send_json({"ok": True})
                return

            if parsed.path == "/api/open-folder":
                fp = body.get("path", "")
                fp = fp.strip() if isinstance(fp, str) else ""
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
        except BadRequestError as e:
            self._send_json({"error": _fmt_exc(e)}, 400)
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
