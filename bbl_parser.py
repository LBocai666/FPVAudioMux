"""
Pure-Python Betaflight Blackbox (Data version 2) binary decoder.

Supports all standard Betaflight 4.x / 2025.x encodings (0,1,3,6,7,8,9,10),
predictors (0..11), frame types (I/P/S/G/H/E), multi-log .bbl files, and
both stripped (motors+gyro+rc+quat) and full (erpm/vbat/curr) blackbox logs.

Hardened against truncated/corrupt frames (transactional per-frame commit,
strict EOF & encoding/predictor validation, logging-resume gap tracking,
firmware-aware Q15 quaternion scaling, and explicit field availability flags).
"""

from dataclasses import dataclass, field
import math
import os
import re
import struct
from typing import Dict, List, Optional, Tuple

import numpy as np


class BBLDecodeError(Exception):
    """Raised on malformed Blackbox header/frame stream."""


class TruncatedFrameError(BBLDecodeError):
    """Raised when a Blackbox frame hits EOF mid-field."""


# Encodings
ENC_SIGNED_VB = 0
ENC_UNSIGNED_VB = 1
ENC_NEG_14BIT = 3
ENC_TAG8_8SVB = 6
ENC_TAG2_3S32 = 7
ENC_TAG8_4S16 = 8
ENC_NULL = 9
ENC_TAG2_3SVARIABLE = 10

SUPPORTED_ENCODINGS = {
    ENC_SIGNED_VB,
    ENC_UNSIGNED_VB,
    ENC_NEG_14BIT,
    ENC_TAG8_8SVB,
    ENC_TAG2_3S32,
    ENC_TAG8_4S16,
    ENC_NULL,
    ENC_TAG2_3SVARIABLE,
}

# Predictors
PRED_ZERO = 0
PRED_PREVIOUS = 1
PRED_STRAIGHT_LINE = 2
PRED_AVERAGE_2 = 3
PRED_MINTHROTTLE = 4
PRED_MOTOR_0 = 5
PRED_INC = 6
PRED_HOME_COORD = 7
PRED_1500 = 8
PRED_VBATREF = 9
PRED_LAST_MAIN_FRAME_TIME = 10
PRED_MINMOTOR = 11

SUPPORTED_PREDICTORS = set(range(12))

# Event IDs
EVT_SYNC_BEEP = 0
EVT_AUTOTUNE_CYCLE_START = 10
EVT_AUTOTUNE_CYCLE_RESULT = 11
EVT_AUTOTUNE_TARGETS = 12
EVT_INFLIGHT_ADJUSTMENT = 13
EVT_LOGGING_RESUME = 14
EVT_DISARM = 15
EVT_FLIGHT_MODE = 30
EVT_IMU_FAILURE = 40
EVT_LOG_END = 255

_LOG_END_MARKER = b"End of log\x00"
_VALID_FRAME_BYTES = {ord("I"), ord("P"), ord("S"), ord("G"), ord("H"), ord("E")}


@dataclass
class BBLData:
    t_s: np.ndarray
    gyro_dps: np.ndarray
    motor_norm: np.ndarray
    motor_raw: np.ndarray
    erpm: Optional[np.ndarray] = None
    rc_cmd: Optional[np.ndarray] = None
    quat: Optional[np.ndarray] = None
    vbat: Optional[np.ndarray] = None
    curr: Optional[np.ndarray] = None
    sample_rate_hz: float = 500.0
    duration_s: float = 0.0
    frame_count: int = 0
    headers: Dict[str, str] = field(default_factory=dict)
    has_motor_data: bool = False
    has_gyro_data: bool = False
    has_valid_rpm: bool = False
    quat_scale_confident: bool = True
    dropped_frames: int = 0
    resync_count: int = 0
    truncated_tail: bool = False
    gap_intervals: List[Tuple[float, float]] = field(default_factory=list)


def _sign_extend_2(b: int) -> int:
    b &= 0x03
    return b - 4 if (b & 0x02) else b


def _sign_extend_4(b: int) -> int:
    b &= 0x0F
    return b - 16 if (b & 0x08) else b


def _sign_extend_6(b: int) -> int:
    b &= 0x3F
    return b - 64 if (b & 0x20) else b


def _sign_extend_14(v: int) -> int:
    v &= 0x3FFF
    return v - 0x4000 if (v & 0x2000) else v


def _sign_extend_24(v: int) -> int:
    v &= 0xFFFFFF
    return v - 0x1000000 if (v & 0x800000) else v


def _c_div2(s: int) -> int:
    """Exact C integer division by 2 (truncates toward zero)."""
    return -((-s) >> 1) if s < 0 else (s >> 1)


def _read_uvarint(buf: bytes, pos: int, end: int) -> Tuple[int, int]:
    res = 0
    shift = 0
    while pos < end:
        b = buf[pos]
        pos += 1
        res |= (b & 0x7F) << shift
        if not (b & 0x80):
            return res, pos
        shift += 7
        if shift > 63:
            raise BBLDecodeError("varint 编码长度超出 64 位上限")
    raise TruncatedFrameError("varint 在到达终止字节前遇到文件末尾")


def _read_svarint(buf: bytes, pos: int, end: int) -> Tuple[int, int]:
    u, pos = _read_uvarint(buf, pos, end)
    return (u >> 1) ^ -(u & 1), pos


def _read_tag2_3s32(buf: bytes, pos: int, end: int) -> Tuple[int, int, int, int]:
    if pos >= end:
        raise TruncatedFrameError("TAG2_3S32 缺少前导字节")
    lead = buf[pos]
    pos += 1
    sel = (lead >> 6) & 0x03
    if sel == 0:
        return (
            _sign_extend_2(lead >> 4),
            _sign_extend_2(lead >> 2),
            _sign_extend_2(lead),
            pos,
        )
    if sel == 1:
        v0 = _sign_extend_4(lead)
        if pos >= end:
            raise TruncatedFrameError("TAG2_3S32 (sel=1) 字节截断")
        b1 = buf[pos]
        pos += 1
        return v0, _sign_extend_4(b1 >> 4), _sign_extend_4(b1), pos
    if sel == 2:
        v0 = _sign_extend_6(lead)
        if pos + 2 > end:
            raise TruncatedFrameError("TAG2_3S32 (sel=2) 字节截断")
        v1 = _sign_extend_6(buf[pos])
        v2 = _sign_extend_6(buf[pos + 1])
        return v0, v1, v2, pos + 2
    # sel == 3: per-field byte width (0->1B, 1->2B, 2->3B, 3->4B) little-endian signed
    vals = [0, 0, 0]
    for k in range(3):
        w = (lead >> (k * 2)) & 0x03
        need = w + 1
        if pos + need > end:
            raise TruncatedFrameError(f"TAG2_3S32 (sel=3, w={w}) 字节截断")
        if w == 0:
            v = buf[pos]
            pos += 1
            vals[k] = v - 256 if v >= 128 else v
        elif w == 1:
            vals[k] = struct.unpack_from("<h", buf, pos)[0]
            pos += 2
        elif w == 2:
            u = buf[pos] | (buf[pos + 1] << 8) | (buf[pos + 2] << 16)
            pos += 3
            vals[k] = _sign_extend_24(u)
        else:
            vals[k] = struct.unpack_from("<i", buf, pos)[0]
            pos += 4
    return vals[0], vals[1], vals[2], pos


def _read_tag2_3svariable(buf: bytes, pos: int, end: int) -> Tuple[int, int, int, int]:
    """ENCODING_TAG2_3SVARIABLE (encoding 10): 2-bit selector + 2-bit / 5-5-4 / 8-7-7 / var-width."""
    if pos >= end:
        raise TruncatedFrameError("TAG2_3SVARIABLE 缺少前导字节")
    lead = buf[pos]
    pos += 1
    sel = (lead >> 6) & 0x03
    if sel == 0:
        return (
            _sign_extend_2(lead >> 4),
            _sign_extend_2(lead >> 2),
            _sign_extend_2(lead),
            pos,
        )
    if sel == 1:
        if pos >= end:
            raise TruncatedFrameError("TAG2_3SVARIABLE (sel=1) 字节截断")
        b1 = buf[pos]
        pos += 1
        comb = ((lead & 0x3F) << 8) | b1
        v0 = (comb >> 9) & 0x1F
        v1 = (comb >> 4) & 0x1F
        v2 = comb & 0x0F
        v0 = v0 - 32 if (v0 & 0x10) else v0
        v1 = v1 - 32 if (v1 & 0x10) else v1
        v2 = v2 - 16 if (v2 & 0x08) else v2
        return v0, v1, v2, pos
    if sel == 2:
        if pos + 2 > end:
            raise TruncatedFrameError("TAG2_3SVARIABLE (sel=2) 字节截断")
        comb = ((lead & 0x3F) << 16) | (buf[pos] << 8) | buf[pos + 1]
        pos += 2
        v0 = (comb >> 14) & 0xFF
        v1 = (comb >> 7) & 0x7F
        v2 = comb & 0x7F
        v0 = v0 - 256 if (v0 & 0x80) else v0
        v1 = v1 - 128 if (v1 & 0x40) else v1
        v2 = v2 - 128 if (v2 & 0x40) else v2
        return v0, v1, v2, pos
    # sel == 3: same as TAG2_3S32 sel==3
    vals = [0, 0, 0]
    for k in range(3):
        w = (lead >> (k * 2)) & 0x03
        need = w + 1
        if pos + need > end:
            raise TruncatedFrameError(f"TAG2_3SVARIABLE (sel=3, w={w}) 字节截断")
        if w == 0:
            v = buf[pos]
            pos += 1
            vals[k] = v - 256 if v >= 128 else v
        elif w == 1:
            vals[k] = struct.unpack_from("<h", buf, pos)[0]
            pos += 2
        elif w == 2:
            u = buf[pos] | (buf[pos + 1] << 8) | (buf[pos + 2] << 16)
            pos += 3
            vals[k] = _sign_extend_24(u)
        else:
            vals[k] = struct.unpack_from("<i", buf, pos)[0]
            pos += 4
    return vals[0], vals[1], vals[2], pos


def _read_tag8_4s16_v2(buf: bytes, pos: int, end: int) -> Tuple[int, int, int, int, int]:
    """Betaflight Data version 2 TAG8_4S16 decoder (4 signed values)."""
    if pos >= end:
        raise TruncatedFrameError("TAG8_4S16 缺少选择字节")
    selector = buf[pos]
    pos += 1
    vals = [0, 0, 0, 0]
    nibble_idx = 0
    buf_byte = 0
    for k in range(4):
        s = selector & 0x03
        selector >>= 2
        if s == 0:
            vals[k] = 0
        elif s == 1:
            if nibble_idx == 0:
                if pos >= end:
                    raise TruncatedFrameError("TAG8_4S16 (4-bit) 字节截断")
                buf_byte = buf[pos]
                pos += 1
                vals[k] = _sign_extend_4(buf_byte >> 4)
                nibble_idx = 1
            else:
                vals[k] = _sign_extend_4(buf_byte & 0x0F)
                nibble_idx = 0
        elif s == 2:
            if pos >= end:
                raise TruncatedFrameError("TAG8_4S16 (8-bit) 字节截断")
            if nibble_idx == 0:
                b = buf[pos]
                pos += 1
                vals[k] = b - 256 if b >= 128 else b
            else:
                b2 = buf[pos]
                pos += 1
                b = ((buf_byte & 0x0F) << 4) | (b2 >> 4)
                buf_byte = b2
                vals[k] = b - 256 if b >= 128 else b
        else:  # s == 3: 16-bit big-endian signed
            if pos + 2 > end:
                raise TruncatedFrameError("TAG8_4S16 (16-bit) 字节截断")
            if nibble_idx == 0:
                v = (buf[pos] << 8) | buf[pos + 1]
                pos += 2
                vals[k] = v - 65536 if v >= 32768 else v
            else:
                b1 = buf[pos]
                b2 = buf[pos + 1]
                pos += 2
                v = ((buf_byte & 0x0F) << 12) | (b1 << 4) | (b2 >> 4)
                buf_byte = b2
                vals[k] = v - 65536 if v >= 32768 else v
    return vals[0], vals[1], vals[2], vals[3], pos


def _read_tag8_8svb(buf: bytes, pos: int, end: int, count: int) -> Tuple[List[int], int]:
    if count <= 1:
        v, pos = _read_svarint(buf, pos, end)
        return [v], pos
    if pos >= end:
        raise TruncatedFrameError("TAG8_8SVB 缺少标志字节")
    header = buf[pos]
    pos += 1
    out = [0] * count
    for k in range(count):
        if header & (1 << k):
            v, pos = _read_svarint(buf, pos, end)
            out[k] = v
    return out, pos


def _decode_field_values(
    buf: bytes,
    pos: int,
    end: int,
    encodings: List[int],
    n_fields: int,
) -> Tuple[List[int], int]:
    out = [0] * n_fields
    i = 0
    while i < n_fields:
        enc = encodings[i]
        if enc == ENC_SIGNED_VB:
            v, pos = _read_svarint(buf, pos, end)
            out[i] = v
            i += 1
        elif enc == ENC_UNSIGNED_VB:
            v, pos = _read_uvarint(buf, pos, end)
            out[i] = v
            i += 1
        elif enc == ENC_NEG_14BIT:
            u, pos = _read_uvarint(buf, pos, end)
            out[i] = -_sign_extend_14(u)
            i += 1
        elif enc == ENC_NULL:
            out[i] = 0
            i += 1
        elif enc == ENC_TAG8_8SVB:
            run = 1
            while i + run < n_fields and run < 8 and encodings[i + run] == ENC_TAG8_8SVB:
                run += 1
            vals, pos = _read_tag8_8svb(buf, pos, end, run)
            out[i : i + run] = vals
            i += run
        elif enc == ENC_TAG2_3S32:
            v0, v1, v2, pos = _read_tag2_3s32(buf, pos, end)
            out[i] = v0
            if i + 1 < n_fields:
                out[i + 1] = v1
            if i + 2 < n_fields:
                out[i + 2] = v2
            i += 3
        elif enc == ENC_TAG2_3SVARIABLE:
            v0, v1, v2, pos = _read_tag2_3svariable(buf, pos, end)
            out[i] = v0
            if i + 1 < n_fields:
                out[i + 1] = v1
            if i + 2 < n_fields:
                out[i + 2] = v2
            i += 3
        elif enc == ENC_TAG8_4S16:
            v0, v1, v2, v3, pos = _read_tag8_4s16_v2(buf, pos, end)
            out[i] = v0
            if i + 1 < n_fields:
                out[i + 1] = v1
            if i + 2 < n_fields:
                out[i + 2] = v2
            if i + 3 < n_fields:
                out[i + 3] = v3
            i += 4
        else:
            raise BBLDecodeError(f"不支持的 Blackbox 字段编码类型: {enc}")
    return out, pos


def _parse_int_list(val: str) -> List[int]:
    if not val:
        return []
    return [int(x.strip()) for x in val.split(",") if x.strip() != ""]


def _parse_hex_or_float(val: str, default: float = 1.0) -> float:
    if not val:
        return default
    s = val.strip()
    if s.lower().startswith("0x"):
        try:
            bits = int(s, 16) & 0xFFFFFFFF
            return struct.unpack("<f", struct.pack("<I", bits))[0]
        except Exception:
            return default
    try:
        return float(s)
    except Exception:
        return default


def _detect_quat_scale_from_headers(headers: Dict[str, str], q_raw: np.ndarray) -> Tuple[float, bool]:
    """
    Determine imuQuaternion integer scaling factor.
    Betaflight 4.5+ / 2025.x logs imuQuaternion scaled by 0x7FFF (32767, Q15).
    Returns (scale, is_confident).
    """
    fw_rev = (headers.get("Firmware revision") or "").strip()
    fw_type = (headers.get("Firmware type") or "").strip().lower()
    if "betaflight" in fw_rev.lower() or "betaflight" in fw_type:
        m = re.search(r"(\d+)\.(\d+)", fw_rev)
        if m:
            major, minor = int(m.group(1)), int(m.group(2))
            if major >= 2025 or major >= 5 or (major == 4 and minor >= 5):
                return 32767.0, True
            return 10000.0, True

    q_max = float(np.max(np.abs(q_raw))) if len(q_raw) else 0.0
    if q_max > 11000.0:
        return 32767.0, True
    return 10000.0, False


def _skip_event_frame(buf: bytes, pos: int, end: int) -> Tuple[int, bool, Optional[Tuple[str, int, int]]]:
    """
    Parse/skip a Betaflight 'E' event frame starting right after 'E'.
    Returns (new_pos, is_log_end, event_info).
    Raises TruncatedFrameError on EOF mid-event, BBLDecodeError on unrecognized/invalid event.
    """
    if pos >= end:
        raise TruncatedFrameError("事件帧缺少事件 ID")
    evt = buf[pos]
    pos += 1
    if evt == EVT_LOG_END:
        if buf[pos : pos + len(_LOG_END_MARKER)] == _LOG_END_MARKER:
            return pos + len(_LOG_END_MARKER), True, None
        raise BBLDecodeError("遇到 0xFF 但缺少合法的 'End of log\\0' 结束标记")
    if evt == EVT_SYNC_BEEP:
        _, pos = _read_uvarint(buf, pos, end)
        return pos, False, None
    if evt == EVT_INFLIGHT_ADJUSTMENT:
        if pos >= end:
            raise TruncatedFrameError("INFLIGHT_ADJUSTMENT 事件截断")
        func = buf[pos]
        pos += 1
        if func & 0x80:
            if pos + 4 > end:
                raise TruncatedFrameError("INFLIGHT_ADJUSTMENT 浮点载荷截断")
            pos += 4
        else:
            _, pos = _read_svarint(buf, pos, end)
        return pos, False, None
    if evt == EVT_LOGGING_RESUME:
        resume_iter, pos = _read_uvarint(buf, pos, end)
        resume_time_us, pos = _read_uvarint(buf, pos, end)
        return pos, False, ("resume", resume_iter, resume_time_us)
    if evt == EVT_DISARM:
        _, pos = _read_uvarint(buf, pos, end)
        return pos, False, None
    if evt == EVT_FLIGHT_MODE:
        _, pos = _read_uvarint(buf, pos, end)
        _, pos = _read_uvarint(buf, pos, end)
        return pos, False, None
    if evt == EVT_IMU_FAILURE:
        _, pos = _read_uvarint(buf, pos, end)
        return pos, False, None
    if evt == EVT_AUTOTUNE_CYCLE_START:
        if pos + 3 > end:
            raise TruncatedFrameError("AUTOTUNE_CYCLE_START 事件截断")
        return pos + 3, False, None
    if evt == EVT_AUTOTUNE_CYCLE_RESULT:
        if pos + 4 > end:
            raise TruncatedFrameError("AUTOTUNE_CYCLE_RESULT 事件截断")
        return pos + 4, False, None
    if evt == EVT_AUTOTUNE_TARGETS:
        if pos + 7 > end:
            raise TruncatedFrameError("AUTOTUNE_TARGETS 事件截断")
        return pos + 7, False, None
    raise BBLDecodeError(f"未知事件帧 ID: {evt}")


def _strictly_increasing_mask(t: np.ndarray) -> np.ndarray:
    """Guarantee np.all(np.diff(t[mask]) > 0) even across non-monotonic dips."""
    n = len(t)
    if n == 0:
        return np.zeros(0, dtype=bool)
    mask = np.zeros(n, dtype=bool)
    last = -math.inf
    for i in range(n):
        v = float(t[i])
        if math.isfinite(v) and v > last:
            mask[i] = True
            last = v
    return mask


def _decode_single_segment(buf: bytes, start_pos: int, end_pos: int) -> Optional[BBLData]:
    pos = start_pos
    headers: Dict[str, str] = {}
    while pos < end_pos and buf[pos : pos + 2] == b"H ":
        nl = buf.find(b"\n", pos, end_pos)
        if nl == -1:
            break
        line = buf[pos + 2 : nl].decode("ascii", errors="replace").strip()
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip()] = v.strip()
        pos = nl + 1

    if "Field I name" not in headers:
        return None

    data_ver = headers.get("Data version", "2").strip()
    if data_ver and data_ver != "2":
        raise BBLDecodeError(f"不支持的 Betaflight Blackbox Data version: {data_ver}（仅支持 Data version 2）")

    i_names = [x.strip() for x in headers["Field I name"].split(",") if x.strip()]
    n_fields = len(i_names)
    if n_fields < 4:
        return None

    i_pred = _parse_int_list(headers.get("Field I predictor", ""))
    i_enc = _parse_int_list(headers.get("Field I encoding", ""))
    p_pred = _parse_int_list(headers.get("Field P predictor", ""))
    p_enc = _parse_int_list(headers.get("Field P encoding", ""))
    if len(i_pred) < n_fields or len(i_enc) < n_fields or len(p_pred) < n_fields or len(p_enc) < n_fields:
        return None

    # Validate all declared encodings & predictors up front
    for enc_list_name, enc_list in (("I", i_enc[:n_fields]), ("P", p_enc[:n_fields])):
        for e in enc_list:
            if e not in SUPPORTED_ENCODINGS:
                raise BBLDecodeError(f"黑匣子 {enc_list_name} 帧包含不支持的编码类型: {e}")
    for pred_list_name, pred_list in (("I", i_pred[:n_fields]), ("P", p_pred[:n_fields])):
        for p in pred_list:
            if p not in SUPPORTED_PREDICTORS:
                raise BBLDecodeError(f"黑匣子 {pred_list_name} 帧包含不支持的预测器类型: {p}")

    # Optional S / G / H frame schemas for clean skipping
    s_enc = _parse_int_list(headers.get("Field S encoding", ""))
    g_enc = _parse_int_list(headers.get("Field G encoding", ""))
    h_enc = _parse_int_list(headers.get("Field H encoding", ""))

    # Reference constants for predictors
    minthrottle = int(headers.get("minthrottle", "1070").split(",")[0])
    motor_out_parts = _parse_int_list(headers.get("motorOutput", "1000,2000"))
    minmotor = motor_out_parts[0] if len(motor_out_parts) >= 1 else minthrottle
    maxmotor = motor_out_parts[1] if len(motor_out_parts) >= 2 else 2000
    vbatref = int(headers.get("vbatref", "4200").split(",")[0])
    p_interval = max(1, int(headers.get("P interval", "1").split(",")[0]))

    name_to_idx = {nm: idx for idx, nm in enumerate(i_names)}
    motor0_idx = name_to_idx.get("motor[0]", -1)
    time_idx = name_to_idx.get("time", 1)
    iter_idx = name_to_idx.get("loopIteration", 0)

    # Identify field indices we want to extract
    gyro_idxs = [name_to_idx.get(f"gyroADC[{c}]", -1) for c in range(3)]
    if any(idx < 0 for idx in gyro_idxs):
        gyro_idxs = [name_to_idx.get(f"gyroUnfilt[{c}]", -1) for c in range(3)]
    motor_idxs = [name_to_idx.get(f"motor[{c}]", -1) for c in range(4)]
    rc_idxs = [name_to_idx.get(f"rcCommand[{c}]", -1) for c in range(4)]
    quat_idxs = [name_to_idx.get(f"imuQuaternion[{c}]", -1) for c in range(3)]
    erpm_idxs = [name_to_idx.get(f"eRPM[{c}]", name_to_idx.get(f"erpm[{c}]", -1)) for c in range(4)]
    vbat_idx = name_to_idx.get("vbatLatest", -1)
    curr_idx = name_to_idx.get("amperageLatest", -1)

    has_gyro = all(idx >= 0 for idx in gyro_idxs)
    has_motors = all(idx >= 0 for idx in motor_idxs)
    has_rc = all(idx >= 0 for idx in rc_idxs)
    has_quat = all(idx >= 0 for idx in quat_idxs)
    has_erpm = all(idx >= 0 for idx in erpm_idxs)

    rows_time: List[int] = []
    rows_gyro: List[Tuple[int, int, int]] = []
    rows_motor: List[Tuple[int, int, int, int]] = []
    rows_rc: List[Tuple[int, int, int, int]] = []
    rows_quat: List[Tuple[int, int, int]] = []
    rows_erpm: List[Tuple[int, int, int, int]] = []
    rows_vbat: List[int] = []
    rows_curr: List[int] = []

    prev = [0] * n_fields
    prev2 = [0] * n_fields
    have_i = False
    last_main_time = 0
    last_iter = -1
    pending_resume: Optional[Tuple[int, int]] = None  # (resume_iter, resume_time_us)
    explicit_gap_us: List[Tuple[int, int]] = []

    dropped_frames = 0
    resync_count = 0
    truncated_tail = False
    lost_sync = False

    ord_I = ord("I")
    ord_P = ord("P")
    ord_S = ord("S")
    ord_G = ord("G")
    ord_H = ord("H")
    ord_E = ord("E")

    def apply_predictors(raw_vals: List[int], preds: List[int], is_p_frame: bool) -> List[int]:
        cur = [0] * n_fields
        for fi in range(n_fields):
            pr = preds[fi]
            val = raw_vals[fi]
            if pr == PRED_ZERO:
                cur[fi] = val
            elif pr == PRED_PREVIOUS:
                cur[fi] = prev[fi] + val
            elif pr == PRED_STRAIGHT_LINE:
                cur[fi] = 2 * prev[fi] - prev2[fi] + val
            elif pr == PRED_AVERAGE_2:
                cur[fi] = _c_div2(prev[fi] + prev2[fi]) + val
            elif pr == PRED_MINTHROTTLE:
                cur[fi] = minthrottle + val
            elif pr == PRED_MOTOR_0:
                base = cur[motor0_idx] if motor0_idx >= 0 else 0
                cur[fi] = base + val
            elif pr == PRED_INC:
                step = p_interval if (is_p_frame and fi == iter_idx) else 1
                cur[fi] = prev[fi] + step + val
            elif pr == PRED_1500:
                cur[fi] = 1500 + val
            elif pr == PRED_VBATREF:
                cur[fi] = vbatref + val
            elif pr == PRED_LAST_MAIN_FRAME_TIME:
                cur[fi] = last_main_time + val
            elif pr == PRED_MINMOTOR:
                cur[fi] = minmotor + val
            elif pr == PRED_HOME_COORD:
                cur[fi] = val
            else:
                raise BBLDecodeError(f"不支持的预测器: {pr}")
        return cur

    def _plausible_frame_values(cur: List[int]) -> bool:
        if has_gyro:
            for gi in gyro_idxs:
                if abs(cur[gi]) > 50_000:
                    return False
        if has_motors:
            for mi in motor_idxs:
                if cur[mi] < -500 or cur[mi] > 10_000:
                    return False
        return True

    max_p_time_jump_us = 2_000_000        # 2 s between consecutive P frames
    max_i_time_jump_us = 10_000_000       # 10 s normal I-frame gap
    max_resume_jump_us = 3_600_000_000    # 1 hour max pause via EVT_LOGGING_RESUME
    valid_frames = 0

    while pos < end_pos:
        ftype = buf[pos]
        pos += 1
        if ftype == ord_I:
            try:
                raw_vals, next_pos = _decode_field_values(buf, pos, end_pos, i_enc, n_fields)
            except TruncatedFrameError:
                truncated_tail = True
                break
            except BBLDecodeError:
                dropped_frames += 1
                have_i = False
                lost_sync = True
                continue

            cur = apply_predictors(raw_vals, i_pred, is_p_frame=False)
            t_cur = cur[time_idx]
            it_cur = cur[iter_idx]

            # Validate timestamp, iteration, plausibility, and trailing frame byte
            if not _plausible_frame_values(cur):
                dropped_frames += 1
                continue

            if rows_time:
                dt_us = t_cur - rows_time[-1]
                di = it_cur - last_iter
                if pending_resume is not None:
                    res_iter, res_time = pending_resume
                    # Betaflight writes an I-frame right after EVT_LOGGING_RESUME matching new time/iter
                    max_allowed = max_resume_jump_us
                    if dt_us <= 0 or dt_us > max_allowed or di < 0 or abs(t_cur - res_time) > 5_000_000:
                        dropped_frames += 1
                        continue
                else:
                    if dt_us < 0 or dt_us > max_i_time_jump_us or di < 0:
                        dropped_frames += 1
                        continue

            # When recovering from lost sync, verify the next byte looks like a valid frame start (or EOF)
            if lost_sync and next_pos < end_pos and buf[next_pos] not in _VALID_FRAME_BYTES:
                dropped_frames += 1
                continue

            if pending_resume is not None and rows_time:
                if t_cur - rows_time[-1] > 150_000:  # > 0.15 s pause
                    explicit_gap_us.append((rows_time[-1], t_cur))
                pending_resume = None

            if lost_sync:
                resync_count += 1
                lost_sync = False

            pos = next_pos
            prev = cur
            prev2 = cur
            have_i = True
            last_main_time = t_cur
            last_iter = it_cur

        elif ftype == ord_P:
            if not have_i:
                continue
            try:
                raw_vals, next_pos = _decode_field_values(buf, pos, end_pos, p_enc, n_fields)
            except TruncatedFrameError:
                truncated_tail = True
                break
            except BBLDecodeError:
                dropped_frames += 1
                have_i = False
                lost_sync = True
                continue

            cur = apply_predictors(raw_vals, p_pred, is_p_frame=True)
            t_cur = cur[time_idx]
            it_cur = cur[iter_idx]
            dt_us = t_cur - rows_time[-1]
            di = it_cur - last_iter
            if dt_us < 0 or dt_us > max_p_time_jump_us or di < 0 or not _plausible_frame_values(cur):
                dropped_frames += 1
                have_i = False
                lost_sync = True
                continue

            pos = next_pos
            prev2 = prev
            prev = cur
            last_main_time = t_cur
            last_iter = it_cur

        elif ftype == ord_S:
            if s_enc:
                try:
                    _, pos = _decode_field_values(buf, pos, end_pos, s_enc, len(s_enc))
                except TruncatedFrameError:
                    truncated_tail = True
                    break
                except BBLDecodeError:
                    have_i = False
                    lost_sync = True
            continue
        elif ftype == ord_G:
            if g_enc:
                try:
                    _, pos = _decode_field_values(buf, pos, end_pos, g_enc, len(g_enc))
                except TruncatedFrameError:
                    truncated_tail = True
                    break
                except BBLDecodeError:
                    have_i = False
                    lost_sync = True
            continue
        elif ftype == ord_H:
            if h_enc:
                try:
                    _, pos = _decode_field_values(buf, pos, end_pos, h_enc, len(h_enc))
                except TruncatedFrameError:
                    truncated_tail = True
                    break
                except BBLDecodeError:
                    have_i = False
                    lost_sync = True
            continue
        elif ftype == ord_E:
            try:
                pos, is_end, evt_info = _skip_event_frame(buf, pos, end_pos)
            except TruncatedFrameError:
                truncated_tail = True
                break
            except BBLDecodeError:
                have_i = False
                lost_sync = True
                continue
            if is_end:
                break
            if evt_info is not None and evt_info[0] == "resume":
                pending_resume = (evt_info[1], evt_info[2])
                have_i = False  # Next main frame after resume must be an I-frame
            continue
        else:
            have_i = False
            lost_sync = True
            continue

        # Transactional commit: only reached after full decode & validation succeeded
        rows_time.append(cur[time_idx])
        if has_gyro:
            rows_gyro.append((cur[gyro_idxs[0]], cur[gyro_idxs[1]], cur[gyro_idxs[2]]))
        if has_motors:
            rows_motor.append((cur[motor_idxs[0]], cur[motor_idxs[1]], cur[motor_idxs[2]], cur[motor_idxs[3]]))
        if has_rc:
            rows_rc.append((cur[rc_idxs[0]], cur[rc_idxs[1]], cur[rc_idxs[2]], cur[rc_idxs[3]]))
        if has_quat:
            rows_quat.append((cur[quat_idxs[0]], cur[quat_idxs[1]], cur[quat_idxs[2]]))
        if has_erpm:
            rows_erpm.append((cur[erpm_idxs[0]], cur[erpm_idxs[1]], cur[erpm_idxs[2]], cur[erpm_idxs[3]]))
        if vbat_idx >= 0:
            rows_vbat.append(cur[vbat_idx])
        if curr_idx >= 0:
            rows_curr.append(cur[curr_idx])
        valid_frames += 1

    if valid_frames < 50:
        return None

    t_us = np.array(rows_time, dtype=np.float64)
    t_us0 = t_us[0]
    t_s_raw = (t_us - t_us0) / 1e6

    # Guarantee strictly increasing finite timestamps
    keep = _strictly_increasing_mask(t_s_raw)
    t_s = t_s_raw[keep]
    if len(t_s) < 50:
        return None

    # Collect recording pause gaps (explicit EVT_LOGGING_RESUME + any large dt > 0.5 s)
    gap_set: List[Tuple[float, float]] = []
    for g0_us, g1_us in explicit_gap_us:
        gs = max(0.0, (g0_us - t_us0) / 1e6)
        ge = min(float(t_s[-1]), (g1_us - t_us0) / 1e6)
        if ge - gs > 0.15:
            gap_set.append((gs, ge))
    dt_all = np.diff(t_s)
    for gi in np.where(dt_all > 0.50)[0]:
        gs, ge = float(t_s[gi]), float(t_s[gi + 1])
        if not any(abs(gs - a) < 0.05 and abs(ge - b) < 0.05 for a, b in gap_set):
            gap_set.append((gs, ge))
    gap_set.sort()

    # Gyro scaling: Betaflight 4.3+ logs gyroADC directly in deg/s when gyro_scale == 1.0 (0x3f800000),
    # whereas older firmware stores rad/s per LSB (< 0.1).
    gyro_scale = _parse_hex_or_float(headers.get("gyro_scale", "0x3f800000"), 1.0)
    high_res = int(headers.get("blackbox_high_resolution", "0").split(",")[0])
    if has_gyro:
        g_raw = np.array(rows_gyro, dtype=np.float64)[keep]
        if abs(gyro_scale - 1.0) < 1e-4:
            gyro_dps = g_raw / 10.0 if high_res else g_raw
        elif 0.0 < gyro_scale < 0.05:
            gyro_dps = g_raw * (gyro_scale * (180.0 / math.pi))
        else:
            gyro_dps = g_raw * gyro_scale
    else:
        gyro_dps = np.zeros((len(t_s), 3), dtype=np.float64)

    # Motors normalization to [0, 1] using motorOutput header range
    if has_motors:
        m_raw = np.array(rows_motor, dtype=np.float64)[keep]
        m_span = max(1.0, float(maxmotor - minmotor))
        m_norm = np.clip((m_raw - float(minmotor)) / m_span, 0.0, 1.0)
    else:
        m_raw = np.zeros((len(t_s), 4), dtype=np.float64)
        m_norm = np.zeros((len(t_s), 4), dtype=np.float64)

    # Optional eRPM -> mechanical RPM with per-motor validity check
    erpm_arr = None
    has_valid_rpm = False
    if has_erpm and rows_erpm:
        poles = max(2, int(headers.get("motor_poles", "12").split(",")[0]))
        e_raw = np.array(rows_erpm, dtype=np.float64)[keep]
        # Betaflight logs eRPM in units of 100 eRPM (blackbox.c: erpm / 100); guard legacy 1 eRPM logs
        mech_rpm_100 = e_raw * 100.0 * (2.0 / poles)
        pos_vals = mech_rpm_100[mech_rpm_100 > 0]
        if len(pos_vals) > 20 and float(np.percentile(pos_vals, 95)) > 120_000.0:
            erpm_arr = e_raw * (2.0 / poles)
        else:
            erpm_arr = mech_rpm_100
        # Require all 4 motors to have meaningful in-range readings (>= 15% of frames in [600, 90000] RPM)
        valid_per_motor = [
            float(np.mean((erpm_arr[:, c] >= 600.0) & (erpm_arr[:, c] <= 90_000.0))) for c in range(4)
        ]
        if all(frac >= 0.15 for frac in valid_per_motor):
            has_valid_rpm = True

    rc_arr = np.array(rows_rc, dtype=np.float64)[keep] if (has_rc and rows_rc) else None

    quat_arr = None
    quat_scale_confident = True
    if has_quat and rows_quat:
        q_raw = np.array(rows_quat, dtype=np.float64)[keep]
        q_scale, quat_scale_confident = _detect_quat_scale_from_headers(headers, q_raw)
        q3 = q_raw / q_scale
        norm3 = np.linalg.norm(q3, axis=1, keepdims=True)
        q3 = np.where(norm3 > 1.0, q3 / np.maximum(norm3, 1e-9), q3)
        sq = np.clip(1.0 - np.sum(q3 * q3, axis=1, keepdims=True), 0.0, 1.0)
        q0 = np.sqrt(sq)
        quat_arr = np.concatenate([q0, q3], axis=1)
        # Ensure quaternion sign continuity for clean interpolation
        for qi in range(1, len(quat_arr)):
            if float(np.dot(quat_arr[qi - 1], quat_arr[qi])) < 0.0:
                quat_arr[qi] = -quat_arr[qi]

    vbat_arr = None
    if vbat_idx >= 0 and rows_vbat:
        vb = np.array(rows_vbat, dtype=np.float64)[keep]
        vbat_arr = vb / 100.0 if np.median(vb) > 50.0 else vb

    curr_arr = None
    if curr_idx >= 0 and rows_curr:
        cr = np.array(rows_curr, dtype=np.float64)[keep]
        curr_arr = cr / 100.0

    # Median sample rate computed over non-gap intervals
    normal_dts = dt_all[dt_all <= 0.1]
    med_dt = float(np.median(normal_dts)) if len(normal_dts) else float(np.median(dt_all))
    fs = 1.0 / med_dt if med_dt > 1e-6 else 500.0

    return BBLData(
        t_s=t_s,
        gyro_dps=gyro_dps,
        motor_norm=m_norm,
        motor_raw=m_raw,
        erpm=erpm_arr,
        rc_cmd=rc_arr,
        quat=quat_arr,
        vbat=vbat_arr,
        curr=curr_arr,
        sample_rate_hz=round(fs, 2),
        duration_s=float(t_s[-1]),
        frame_count=len(t_s),
        headers=headers,
        has_motor_data=has_motors,
        has_gyro_data=has_gyro,
        has_valid_rpm=has_valid_rpm,
        quat_scale_confident=quat_scale_confident,
        dropped_frames=dropped_frames,
        resync_count=resync_count,
        truncated_tail=truncated_tail,
        gap_intervals=gap_set,
    )


def parse_bbl(bbl_path: str) -> BBLData:
    """
    Decode a Betaflight Blackbox (.bbl / .bfl) file natively in pure Python.
    Automatically handles multi-log .bbl files by picking the longest valid flight log.
    """
    if not os.path.isfile(bbl_path):
        raise RuntimeError(f"黑匣子文件不存在: {bbl_path}")
    size = os.path.getsize(bbl_path)
    if size < 2048:
        raise RuntimeError(f"黑匣子文件过小或为空 ({size} B): {os.path.basename(bbl_path)}")

    with open(bbl_path, "rb") as f:
        buf = f.read()

    marker = b"H Product:Blackbox flight data recorder"
    starts: List[int] = []
    idx = 0
    while True:
        found = buf.find(marker, idx)
        if found == -1:
            break
        starts.append(found)
        idx = found + len(marker)

    if not starts:
        raise RuntimeError(f"未识别到有效的 Betaflight Blackbox 文件头: {os.path.basename(bbl_path)}")

    best: Optional[BBLData] = None
    last_err: Optional[Exception] = None
    for si, s_pos in enumerate(starts):
        e_pos = starts[si + 1] if si + 1 < len(starts) else len(buf)
        try:
            seg = _decode_single_segment(buf, s_pos, e_pos)
        except BBLDecodeError as exc:
            last_err = exc
            continue
        if seg is not None:
            if best is None or seg.duration_s > best.duration_s:
                best = seg

    if best is None or best.frame_count < 50 or best.duration_s < 0.5:
        if last_err is not None:
            raise RuntimeError(f"黑匣子 {os.path.basename(bbl_path)} 解码失败: {last_err}") from last_err
        raise RuntimeError(
            f"黑匣子 {os.path.basename(bbl_path)} 中没有有效飞行帧（可能是未开启录制开关的 6KB 空日志）"
        )
    return best
