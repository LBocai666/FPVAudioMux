"""
Pure-Python Betaflight Blackbox (Data version 2) binary decoder.

Supports all standard Betaflight 4.x / 2025.x encodings (0,1,3,6,7,8,9,10),
predictors (0..11), frame types (I/P/S/G/H/E), multi-log .bbl files, and
both stripped (motors+gyro+rc+quat) and full (erpm/vbat/curr) blackbox logs.
"""

from dataclasses import dataclass, field
import math
import os
import struct
from typing import Dict, List, Optional, Tuple

import numpy as np


# Encodings
ENC_SIGNED_VB = 0
ENC_UNSIGNED_VB = 1
ENC_NEG_14BIT = 3
ENC_TAG8_8SVB = 6
ENC_TAG2_3S32 = 7
ENC_TAG8_4S16 = 8
ENC_NULL = 9
ENC_TAG2_3SVARIABLE = 10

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
            break
    return res, pos


def _read_svarint(buf: bytes, pos: int, end: int) -> Tuple[int, int]:
    u, pos = _read_uvarint(buf, pos, end)
    return (u >> 1) ^ -(u & 1), pos


def _read_tag2_3s32(buf: bytes, pos: int, end: int) -> Tuple[int, int, int, int]:
    if pos >= end:
        return 0, 0, 0, end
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
            return v0, 0, 0, end
        b1 = buf[pos]
        pos += 1
        return v0, _sign_extend_4(b1 >> 4), _sign_extend_4(b1), pos
    if sel == 2:
        v0 = _sign_extend_6(lead)
        if pos + 2 > end:
            return v0, 0, 0, end
        v1 = _sign_extend_6(buf[pos])
        v2 = _sign_extend_6(buf[pos + 1])
        return v0, v1, v2, pos + 2
    # sel == 3: per-field byte width (0->1B, 1->2B, 2->3B, 3->4B) little-endian signed
    vals = [0, 0, 0]
    for k in range(3):
        w = (lead >> (k * 2)) & 0x03
        if w == 0:
            if pos >= end:
                return vals[0], vals[1], vals[2], end
            v = buf[pos]
            pos += 1
            vals[k] = v - 256 if v >= 128 else v
        elif w == 1:
            if pos + 2 > end:
                return vals[0], vals[1], vals[2], end
            vals[k] = struct.unpack_from("<h", buf, pos)[0]
            pos += 2
        elif w == 2:
            if pos + 3 > end:
                return vals[0], vals[1], vals[2], end
            u = buf[pos] | (buf[pos + 1] << 8) | (buf[pos + 2] << 16)
            pos += 3
            vals[k] = _sign_extend_24(u)
        else:
            if pos + 4 > end:
                return vals[0], vals[1], vals[2], end
            vals[k] = struct.unpack_from("<i", buf, pos)[0]
            pos += 4
    return vals[0], vals[1], vals[2], pos


def _read_tag2_3svariable(buf: bytes, pos: int, end: int) -> Tuple[int, int, int, int]:
    """ENCODING_TAG2_3SVARIABLE (encoding 10): 2-bit selector + 2-bit / 5-5-4 / 8-7-7 / varint."""
    if pos >= end:
        return 0, 0, 0, end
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
        # 5-5-4 bit (14 bits across lead[5:0] and next byte)
        if pos >= end:
            return 0, 0, 0, end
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
        # 8-7-7 bit (22 bits across lead[5:0] and next 2 bytes)
        if pos + 2 > end:
            return 0, 0, 0, end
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
        if w == 0:
            if pos >= end:
                return vals[0], vals[1], vals[2], end
            v = buf[pos]
            pos += 1
            vals[k] = v - 256 if v >= 128 else v
        elif w == 1:
            if pos + 2 > end:
                return vals[0], vals[1], vals[2], end
            vals[k] = struct.unpack_from("<h", buf, pos)[0]
            pos += 2
        elif w == 2:
            if pos + 3 > end:
                return vals[0], vals[1], vals[2], end
            u = buf[pos] | (buf[pos + 1] << 8) | (buf[pos + 2] << 16)
            pos += 3
            vals[k] = _sign_extend_24(u)
        else:
            if pos + 4 > end:
                return vals[0], vals[1], vals[2], end
            vals[k] = struct.unpack_from("<i", buf, pos)[0]
            pos += 4
    return vals[0], vals[1], vals[2], pos


def _read_tag8_4s16_v2(buf: bytes, pos: int, end: int) -> Tuple[int, int, int, int, int]:
    """Betaflight Data version 2 TAG8_4S16 decoder (4 signed values)."""
    if pos >= end:
        return 0, 0, 0, 0, end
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
                    return vals[0], vals[1], vals[2], vals[3], end
                buf_byte = buf[pos]
                pos += 1
                vals[k] = _sign_extend_4(buf_byte >> 4)
                nibble_idx = 1
            else:
                vals[k] = _sign_extend_4(buf_byte & 0x0F)
                nibble_idx = 0
        elif s == 2:
            if nibble_idx == 0:
                if pos >= end:
                    return vals[0], vals[1], vals[2], vals[3], end
                b = buf[pos]
                pos += 1
                vals[k] = b - 256 if b >= 128 else b
            else:
                if pos >= end:
                    return vals[0], vals[1], vals[2], vals[3], end
                b2 = buf[pos]
                pos += 1
                b = ((buf_byte & 0x0F) << 4) | (b2 >> 4)
                buf_byte = b2
                vals[k] = b - 256 if b >= 128 else b
        else:  # s == 3: 16-bit big-endian signed
            if nibble_idx == 0:
                if pos + 2 > end:
                    return vals[0], vals[1], vals[2], vals[3], end
                v = (buf[pos] << 8) | buf[pos + 1]
                pos += 2
                vals[k] = v - 65536 if v >= 32768 else v
            else:
                if pos + 2 > end:
                    return vals[0], vals[1], vals[2], vals[3], end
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
        return [0] * count, end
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
    while i < n_fields and pos <= end:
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
            if i < n_fields:
                out[i] = v0
            if i + 1 < n_fields:
                out[i + 1] = v1
            if i + 2 < n_fields:
                out[i + 2] = v2
            i += 3
        elif enc == ENC_TAG2_3SVARIABLE:
            v0, v1, v2, pos = _read_tag2_3svariable(buf, pos, end)
            if i < n_fields:
                out[i] = v0
            if i + 1 < n_fields:
                out[i + 1] = v1
            if i + 2 < n_fields:
                out[i + 2] = v2
            i += 3
        elif enc == ENC_TAG8_4S16:
            v0, v1, v2, v3, pos = _read_tag8_4s16_v2(buf, pos, end)
            if i < n_fields:
                out[i] = v0
            if i + 1 < n_fields:
                out[i + 1] = v1
            if i + 2 < n_fields:
                out[i + 2] = v2
            if i + 3 < n_fields:
                out[i + 3] = v3
            i += 4
        else:
            # Fallback to signed VB for unknown encodings
            v, pos = _read_svarint(buf, pos, end)
            out[i] = v
            i += 1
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


def _skip_event_frame(buf: bytes, pos: int, end: int) -> Tuple[int, bool]:
    """Skip a Betaflight 'E' event frame starting right after 'E'. Returns (new_pos, is_log_end)."""
    if pos >= end:
        return end, True
    evt = buf[pos]
    pos += 1
    if evt == EVT_LOG_END:
        # Usually followed by b"End of log\x00"
        marker = b"End of log\x00"
        if buf[pos : pos + len(marker)] == marker:
            pos += len(marker)
        return pos, True
    if evt == EVT_SYNC_BEEP:
        _, pos = _read_uvarint(buf, pos, end)
        return pos, False
    if evt == EVT_INFLIGHT_ADJUSTMENT:
        if pos < end:
            func = buf[pos]
            pos += 1
            if func & 0x80:
                pos = min(end, pos + 4)
            else:
                _, pos = _read_svarint(buf, pos, end)
        return pos, False
    if evt == EVT_LOGGING_RESUME:
        _, pos = _read_uvarint(buf, pos, end)
        _, pos = _read_uvarint(buf, pos, end)
        return pos, False
    if evt == EVT_DISARM:
        _, pos = _read_uvarint(buf, pos, end)
        return pos, False
    if evt == EVT_FLIGHT_MODE:
        _, pos = _read_uvarint(buf, pos, end)
        _, pos = _read_uvarint(buf, pos, end)
        return pos, False
    if evt == EVT_IMU_FAILURE:
        _, pos = _read_uvarint(buf, pos, end)
        return pos, False
    if evt == EVT_AUTOTUNE_CYCLE_START:
        pos = min(end, pos + 3)
        return pos, False
    if evt == EVT_AUTOTUNE_CYCLE_RESULT:
        pos = min(end, pos + 4)
        return pos, False
    if evt == EVT_AUTOTUNE_TARGETS:
        pos = min(end, pos + 7)
        return pos, False
    # Unknown event: advance 1 byte conservatively
    return min(end, pos), False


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

    i_names = [x.strip() for x in headers["Field I name"].split(",") if x.strip()]
    n_fields = len(i_names)
    if n_fields < 4:
        return None

    i_signed = _parse_int_list(headers.get("Field I signed", ""))
    i_pred = _parse_int_list(headers.get("Field I predictor", ""))
    i_enc = _parse_int_list(headers.get("Field I encoding", ""))
    p_pred = _parse_int_list(headers.get("Field P predictor", ""))
    p_enc = _parse_int_list(headers.get("Field P encoding", ""))
    if len(i_pred) < n_fields or len(i_enc) < n_fields or len(p_pred) < n_fields or len(p_enc) < n_fields:
        return None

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

    # Fast local bindings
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
            else:
                cur[fi] = val
        return cur

    # Sanity check bounds to survive occasional corrupt bytes
    max_time_jump_us = 2_000_000  # 2 seconds
    valid_frames = 0

    while pos < end_pos:
        ftype = buf[pos]
        pos += 1
        if ftype == ord_I:
            raw_vals, next_pos = _decode_field_values(buf, pos, end_pos, i_enc, n_fields)
            cur = apply_predictors(raw_vals, i_pred, is_p_frame=False)
            # Validate monotonic timestamp against previous valid frame if already synced
            if have_i and rows_time:
                dt_us = cur[time_idx] - rows_time[-1]
                if dt_us < 0 or dt_us > 10_000_000:
                    # Likely false sync on random byte 'I', step forward conservatively
                    continue
            pos = next_pos
            prev = cur
            prev2 = cur
            have_i = True
            last_main_time = cur[time_idx]
        elif ftype == ord_P:
            if not have_i:
                continue
            raw_vals, next_pos = _decode_field_values(buf, pos, end_pos, p_enc, n_fields)
            cur = apply_predictors(raw_vals, p_pred, is_p_frame=True)
            dt_us = cur[time_idx] - rows_time[-1]
            if dt_us < 0 or dt_us > max_time_jump_us:
                # Lost sync; wait for next I-frame
                have_i = False
                continue
            pos = next_pos
            prev2 = prev
            prev = cur
            last_main_time = cur[time_idx]
        elif ftype == ord_S:
            if s_enc:
                _, pos = _decode_field_values(buf, pos, end_pos, s_enc, len(s_enc))
            continue
        elif ftype == ord_G:
            if g_enc:
                _, pos = _decode_field_values(buf, pos, end_pos, g_enc, len(g_enc))
            continue
        elif ftype == ord_H:
            if h_enc:
                _, pos = _decode_field_values(buf, pos, end_pos, h_enc, len(h_enc))
            continue
        elif ftype == ord_E:
            pos, is_end = _skip_event_frame(buf, pos, end_pos)
            if is_end:
                break
            continue
        else:
            # Unknown byte / padding / lost sync -> resync on next I-frame
            have_i = False
            continue

        # Record valid I/P frame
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
    t_s = (t_us - t_us[0]) / 1e6

    # Ensure strictly monotonic timestamps (drop rare duplicate timestamps)
    dt = np.diff(t_s)
    keep = np.concatenate(([True], dt > 0.0))
    t_s = t_s[keep]
    if len(t_s) < 50:
        return None

    # Gyro scaling: Betaflight 4.3+ logs gyroADC directly in deg/s when gyro_scale == 1.0 (0x3f800000),
    # whereas older firmware stores rad/s per LSB (< 0.1).
    gyro_scale = _parse_hex_or_float(headers.get("gyro_scale", "0x3f800000"), 1.0)
    high_res = int(headers.get("blackbox_high_resolution", "0").split(",")[0])
    if has_gyro:
        g_raw = np.array(rows_gyro, dtype=np.float64)[keep]
        if abs(gyro_scale - 1.0) < 1e-4:
            gyro_dps = g_raw / 10.0 if high_res else g_raw
        elif 0.0 < gyro_scale < 0.05:
            # Older BF format: gyro_scale converts raw LSB to rad/s
            gyro_dps = g_raw * (gyro_scale * (180.0 / math.pi))
        else:
            gyro_dps = g_raw * gyro_scale
    else:
        gyro_dps = np.zeros((len(t_s), 3), dtype=np.float64)

    # Motors normalization to [0, 1] using motorOutput header range
    if has_motors:
        m_raw = np.array(rows_motor, dtype=np.float64)[keep]
        m_span = max(1.0, float(maxmotor - minmotor))
        # Note: Betaflight idle sits near motorOutput[0]; map [minmotor, maxmotor] -> [0, 1]
        m_norm = np.clip((m_raw - float(minmotor)) / m_span, 0.0, 1.0)
    else:
        m_raw = np.zeros((len(t_s), 4), dtype=np.float64)
        m_norm = np.zeros((len(t_s), 4), dtype=np.float64)

    # Optional eRPM -> mechanical RPM
    erpm_arr = None
    if has_erpm and rows_erpm:
        poles = max(2, int(headers.get("motor_poles", "12").split(",")[0]))
        e_raw = np.array(rows_erpm, dtype=np.float64)[keep]
        # Betaflight logs eRPM in units of 100 eRPM (or 10 eRPM depending on firmware); normalize cleanly
        # Typical 2-5" motor mechanical RPM is 2,000 - 45,000 -> eRPM = RPM * (poles / 2)
        mech_rpm_100 = e_raw * 100.0 * (2.0 / poles)
        if np.percentile(mech_rpm_100, 95) > 120_000.0:
            erpm_arr = e_raw * (2.0 / poles)
        else:
            erpm_arr = mech_rpm_100

    rc_arr = np.array(rows_rc, dtype=np.float64)[keep] if (has_rc and rows_rc) else None

    quat_arr = None
    if has_quat and rows_quat:
        # Betaflight 4.5+/2025.x logs imuQuaternion[0..2] scaled by 32767 (int16 Q15);
        # older firmware may use 10000. Auto-detect scale and normalize cleanly.
        q_raw = np.array(rows_quat, dtype=np.float64)[keep]
        q_max = float(np.max(np.abs(q_raw))) if len(q_raw) else 0.0
        q_scale = 32767.0 if q_max > 11000.0 else 10000.0
        q3 = q_raw / q_scale
        norm3 = np.linalg.norm(q3, axis=1, keepdims=True)
        q3 = np.where(norm3 > 1.0, q3 / np.maximum(norm3, 1e-9), q3)
        sq = np.clip(1.0 - np.sum(q3 * q3, axis=1, keepdims=True), 0.0, 1.0)
        q0 = np.sqrt(sq)
        quat_arr = np.concatenate([q0, q3], axis=1)

    vbat_arr = None
    if vbat_idx >= 0 and rows_vbat:
        vb = np.array(rows_vbat, dtype=np.float64)[keep]
        # Betaflight vbatLatest is typically in 0.01V (centivolts) -> divide by 100 if > 50
        vbat_arr = vb / 100.0 if np.median(vb) > 50.0 else vb

    curr_arr = None
    if curr_idx >= 0 and rows_curr:
        cr = np.array(rows_curr, dtype=np.float64)[keep]
        curr_arr = cr / 100.0

    med_dt = float(np.median(np.diff(t_s)))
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
    for si, s_pos in enumerate(starts):
        e_pos = starts[si + 1] if si + 1 < len(starts) else len(buf)
        seg = _decode_single_segment(buf, s_pos, e_pos)
        if seg is not None:
            if best is None or seg.duration_s > best.duration_s:
                best = seg

    if best is None or best.frame_count < 50 or best.duration_s < 0.5:
        raise RuntimeError(
            f"黑匣子 {os.path.basename(bbl_path)} 中没有有效飞行帧（可能是未开启录制开关的 6KB 空日志）"
        )
    return best
