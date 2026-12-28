"""
Zero-dependency Betaflight Blackbox MSP v1 + MSC USB drive exporter & flash eraser.

Hard safety boundaries:
  - Whitelisted MSP v1 commands only (read-only queries, MSP_REBOOT(MSC), MSP_DATAFLASH_ERASE).
  - Never implements or sends any PID/mode/port/CLI/EEPROM-save configuration commands.
  - Pure stdlib implementation using ctypes + winreg on Windows (no pyserial dependency).
  - Supports full dependency injection for hardware-free unit testing.
"""

from __future__ import annotations

import ctypes
import datetime
import hashlib
import os
import re
import struct
import sys
import threading
import time
import uuid
from typing import Callable, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# MSP v1 Protocol Whitelist & Helpers
# ---------------------------------------------------------------------------

MSP_API_VERSION = 1
MSP_FC_VARIANT = 2
MSP_FC_VERSION = 3
MSP_BOARD_INFO = 4
MSP_NAME = 10
MSP_REBOOT = 68
MSP_DATAFLASH_SUMMARY = 70
MSP_DATAFLASH_ERASE = 72
MSP_STATUS = 101
MSP_BOXIDS = 119

MSP_REBOOT_MSC = 2

ALLOWED_MSP_COMMANDS = frozenset(
    {
        MSP_API_VERSION,
        MSP_FC_VARIANT,
        MSP_FC_VERSION,
        MSP_BOARD_INFO,
        MSP_NAME,
        MSP_REBOOT,
        MSP_DATAFLASH_SUMMARY,
        MSP_DATAFLASH_ERASE,
        MSP_STATUS,
        MSP_BOXIDS,
    }
)

# Common USB CDC VCP VID/PID prefixes for STM32 / AT32 Betaflight flight controllers
_BF_USB_PRIORITY_IDS = (
    "VID_0483&PID_5740",
    "VID_2E3C&PID_5740",
    "VID_0483&PID_374B",
    "VID_26AC&PID_0011",
)

_SKIP_USB_HINTS = ("bluetooth", "bth", "modem")


class MSPError(RuntimeError):
    """Raised on malformed MSP frame, timeout, or FC error response."""


class SerialBusyError(RuntimeError):
    """Raised when a target COM port is locked/occupied by another program."""


class BusyConflictError(RuntimeError):
    """Raised when a concurrent FC blackbox operation conflicts (HTTP 409)."""


def _xor_checksum(length: int, cmd: int, payload: bytes) -> int:
    chk = (length & 0xFF) ^ (cmd & 0xFF)
    for b in payload:
        chk ^= b
    return chk & 0xFF


def pack_msp_v1(cmd: int, payload: bytes = b"") -> bytes:
    """Pack a whitelisted MSP v1 request frame ($M<)."""
    if cmd not in ALLOWED_MSP_COMMANDS:
        raise MSPError(f"拒绝未授权的 MSP 命令码: {cmd}")
    if not isinstance(payload, (bytes, bytearray)):
        raise MSPError("MSP payload 必须是 bytes")
    raw = bytes(payload)
    if len(raw) > 255:
        raise MSPError(f"MSP v1 payload 过长: {len(raw)}")
    if cmd == MSP_REBOOT and raw != bytes([MSP_REBOOT_MSC]):
        raise MSPError("MSP_REBOOT 仅允许切入 MSC 大容量存储模式 (payload=2)")
    if cmd == MSP_DATAFLASH_ERASE and raw != b"":
        raise MSPError("MSP_DATAFLASH_ERASE 不允许携带额外载荷")
    chk = _xor_checksum(len(raw), cmd, raw)
    return b"$M<" + bytes([len(raw), cmd]) + raw + bytes([chk])


def parse_msp_v1(buf: bytes, expected_cmd: Optional[int] = None) -> Tuple[int, bytes, bool]:
    """Parse the first valid MSP v1 response frame ($M> / $M!) from buf."""
    if not isinstance(buf, (bytes, bytearray)):
        raise MSPError("MSP 缓冲区无效")
    data = bytes(buf)
    idx_ok = data.find(b"$M>")
    idx_err = data.find(b"$M!")
    candidates = [i for i in (idx_ok, idx_err) if i >= 0]
    if not candidates:
        raise MSPError("未收到有效的 MSP v1 回复帧头")
    idx = min(candidates)
    is_err = idx == idx_err

    if idx + 6 > len(data):
        raise MSPError("MSP 回复帧头不完整")
    length = data[idx + 3]
    cmd = data[idx + 4]
    frame_end = idx + 6 + length
    if frame_end > len(data):
        raise MSPError("MSP 回复帧体截断")
    payload = data[idx + 5 : idx + 5 + length]
    chk_recv = data[idx + 5 + length]
    chk_calc = _xor_checksum(length, cmd, payload)
    if chk_recv != chk_calc:
        raise MSPError(f"MSP 校验和错误 (cmd={cmd}, recv=0x{chk_recv:02x}, calc=0x{chk_calc:02x})")
    if is_err:
        raise MSPError(f"飞控拒绝执行 MSP 命令 {cmd}")
    if expected_cmd is not None and cmd != expected_cmd:
        raise MSPError(f"MSP 回复命令不匹配: 期望 {expected_cmd}, 实际 {cmd}")
    return cmd, payload, True


def parse_dataflash_summary(payload: bytes) -> Dict:
    """Decode MSP_DATAFLASH_SUMMARY (cmd 70) response."""
    if len(payload) < 13:
        raise MSPError(f"MSP_DATAFLASH_SUMMARY 长度不足 ({len(payload)} < 13)")
    flags, sectors, total_bytes, used_bytes = struct.unpack_from("<BIII", payload, 0)
    ready = bool(flags & 0x01)
    supported = bool(flags & 0x02)
    used_pct = round((used_bytes / float(total_bytes)) * 100.0, 2) if total_bytes > 0 else 0.0
    return {
        "ready": ready,
        "supported": supported,
        "sectors": int(sectors),
        "total_bytes": int(total_bytes),
        "used_bytes": int(used_bytes),
        "used_pct": used_pct,
    }


def parse_board_info(payload: bytes) -> Dict:
    """Decode MSP_BOARD_INFO (cmd 4) safely across BF versions."""
    if len(payload) < 4:
        return {"board_id": "", "target_name": "", "board_name": ""}
    board_id = payload[:4].decode("ascii", errors="replace").strip("\x00 ")
    target_name = ""
    board_name = ""
    if len(payload) >= 9:
        tlen = payload[8]
        pos = 9
        if tlen > 0 and pos + tlen <= len(payload):
            target_name = payload[pos : pos + tlen].decode("utf-8", errors="replace").strip("\x00 ")
            pos += tlen
            if pos < len(payload):
                blen = payload[pos]
                pos += 1
                if blen > 0 and pos + blen <= len(payload):
                    board_name = payload[pos : pos + blen].decode("utf-8", errors="replace").strip("\x00 ")
    return {
        "board_id": board_id,
        "target_name": target_name,
        "board_name": board_name or target_name or board_id,
    }


def is_armed_from_status(box_ids_payload: bytes, status_payload: bytes) -> bool:
    """Check armed state via BOXARM permanent ID (0) in MSP_BOXIDS + MSP_STATUS flags."""
    if len(status_payload) < 10:
        raise MSPError(f"MSP_STATUS 长度不足 ({len(status_payload)} < 10)")
    flight_mode_flags = struct.unpack_from("<I", status_payload, 6)[0]
    box_ids = list(box_ids_payload) if box_ids_payload else []
    if 0 in box_ids:
        arm_bit = box_ids.index(0)
        return bool(flight_mode_flags & (1 << arm_bit))
    return bool(flight_mode_flags & 0x01)


# ---------------------------------------------------------------------------
# Win32 Zero-Dependency Serial Port & USB Enumeration
# ---------------------------------------------------------------------------

DCB_FBINARY_MASK = 1 << 0
DCB_FDTR_SHIFT = 4
DCB_FDTR_MASK = 0x3 << DCB_FDTR_SHIFT
DTR_CONTROL_DISABLE = 0
DTR_CONTROL_ENABLE = 1
DTR_CONTROL_HANDSHAKE = 2

DCB_FRTS_SHIFT = 12
DCB_FRTS_MASK = 0x3 << DCB_FRTS_SHIFT
RTS_CONTROL_DISABLE = 0
RTS_CONTROL_ENABLE = 1
RTS_CONTROL_HANDSHAKE = 2
RTS_CONTROL_TOGGLE = 3


def build_dcb_bitfields(binary: bool = True, dtr_control: int = DTR_CONTROL_ENABLE, rts_control: int = RTS_CONTROL_ENABLE) -> int:
    """Pack Win32 DCB fBitFields explicitly without fragile ctypes bitfield packing."""
    val = 0
    if binary:
        val |= DCB_FBINARY_MASK
    val |= (int(dtr_control) & 0x3) << DCB_FDTR_SHIFT
    val |= (int(rts_control) & 0x3) << DCB_FRTS_SHIFT
    return val


class DCB(ctypes.Structure):
    _fields_ = [
        ("DCBlength", ctypes.c_uint32),
        ("BaudRate", ctypes.c_uint32),
        ("fBitFields", ctypes.c_uint32),
        ("wReserved", ctypes.c_uint16),
        ("XonLim", ctypes.c_uint16),
        ("XoffLim", ctypes.c_uint16),
        ("ByteSize", ctypes.c_uint8),
        ("Parity", ctypes.c_uint8),
        ("StopBits", ctypes.c_uint8),
        ("XonChar", ctypes.c_char),
        ("XoffChar", ctypes.c_char),
        ("ErrorChar", ctypes.c_char),
        ("EofChar", ctypes.c_char),
        ("EvtChar", ctypes.c_char),
        ("wReserved1", ctypes.c_uint16),
    ]


class COMMTIMEOUTS(ctypes.Structure):
    _fields_ = [
        ("ReadIntervalTimeout", ctypes.c_uint32),
        ("ReadTotalTimeoutMultiplier", ctypes.c_uint32),
        ("ReadTotalTimeoutConstant", ctypes.c_uint32),
        ("WriteTotalTimeoutMultiplier", ctypes.c_uint32),
        ("WriteTotalTimeoutConstant", ctypes.c_uint32),
    ]


# Explicit structural checks against Win32 ABI layout
assert ctypes.sizeof(DCB) == 28, f"DCB size mismatch: {ctypes.sizeof(DCB)}"
assert ctypes.sizeof(COMMTIMEOUTS) == 20, f"COMMTIMEOUTS size mismatch: {ctypes.sizeof(COMMTIMEOUTS)}"
assert DCB.fBitFields.offset == 8
assert DCB.ByteSize.offset == 18
assert DCB.StopBits.offset == 20
assert DCB.wReserved1.offset == 26


_WIN32_APIS = None
_WIN32_LOCK = threading.Lock()

_GENERIC_READ = 0x80000000
_GENERIC_WRITE = 0x40000000
_FILE_SHARE_READ = 0x00000001
_FILE_SHARE_WRITE = 0x00000002
_OPEN_EXISTING = 3
_ERROR_ACCESS_DENIED = 5
_ERROR_SHARING_VIOLATION = 32
_PURGE_ALL = 0x000F
_DRIVE_REMOVABLE = 2

_FSCTL_LOCK_VOLUME = 0x00090018
_FSCTL_DISMOUNT_VOLUME = 0x00090020
_IOCTL_STORAGE_MEDIA_REMOVAL = 0x002D4804
_IOCTL_STORAGE_EJECT_MEDIA = 0x002D4808
_INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value


def _get_win32():
    global _WIN32_APIS
    if sys.platform != "win32":
        raise RuntimeError("串口与可移动磁盘直连功能仅支持 Windows 系统")
    if _WIN32_APIS is not None:
        return _WIN32_APIS
    with _WIN32_LOCK:
        if _WIN32_APIS is not None:
            return _WIN32_APIS
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)

        k32.CreateFileW.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
        ]
        k32.CreateFileW.restype = ctypes.c_void_p

        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.CloseHandle.restype = ctypes.c_int

        k32.GetCommState.argtypes = [ctypes.c_void_p, ctypes.POINTER(DCB)]
        k32.GetCommState.restype = ctypes.c_int

        k32.SetCommState.argtypes = [ctypes.c_void_p, ctypes.POINTER(DCB)]
        k32.SetCommState.restype = ctypes.c_int

        k32.SetCommTimeouts.argtypes = [ctypes.c_void_p, ctypes.POINTER(COMMTIMEOUTS)]
        k32.SetCommTimeouts.restype = ctypes.c_int

        k32.PurgeComm.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.PurgeComm.restype = ctypes.c_int

        k32.WriteFile.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_void_p,
        ]
        k32.WriteFile.restype = ctypes.c_int

        k32.ReadFile.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_void_p,
        ]
        k32.ReadFile.restype = ctypes.c_int

        k32.GetLogicalDrives.argtypes = []
        k32.GetLogicalDrives.restype = ctypes.c_uint32

        k32.GetDriveTypeW.argtypes = [ctypes.c_wchar_p]
        k32.GetDriveTypeW.restype = ctypes.c_uint32

        k32.GetVolumeInformationW.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_wchar_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_wchar_p,
            ctypes.c_uint32,
        ]
        k32.GetVolumeInformationW.restype = ctypes.c_int

        k32.GetDiskFreeSpaceExW.argtypes = [
            ctypes.c_wchar_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        k32.GetDiskFreeSpaceExW.restype = ctypes.c_int

        k32.DeviceIoControl.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_void_p,
        ]
        k32.DeviceIoControl.restype = ctypes.c_int

        _WIN32_APIS = k32
        return k32


class Win32SerialPort:
    """Short-lived Win32 serial port handle with explicit DCB & timeout setup."""

    def __init__(self, port: str, baudrate: int = 115200, timeout_ms: int = 250):
        self.port = port
        self.baudrate = int(baudrate)
        self.timeout_ms = int(timeout_ms)
        self._k32 = _get_win32()
        self._handle: Optional[int] = None

        dev_path = f"\\\\.\\{port}"
        h = self._k32.CreateFileW(
            dev_path,
            _GENERIC_READ | _GENERIC_WRITE,
            0,
            None,
            _OPEN_EXISTING,
            0,
            None,
        )
        if not h or h == _INVALID_HANDLE_VALUE:
            err = ctypes.get_last_error()
            if err in (_ERROR_ACCESS_DENIED, _ERROR_SHARING_VIOLATION):
                raise SerialBusyError(
                    f"串口 {port} 已被占用（请先关闭 Betaflight 地面站或关闭其「自动连接」后再重试）"
                )
            raise OSError(f"无法打开串口 {port} (WinError {err})")
        self._handle = h
        try:
            dcb = DCB()
            dcb.DCBlength = ctypes.sizeof(DCB)
            if not self._k32.GetCommState(self._handle, ctypes.byref(dcb)):
                raise OSError(f"GetCommState 失败 (WinError {ctypes.get_last_error()})")
            dcb.BaudRate = self.baudrate
            dcb.fBitFields = build_dcb_bitfields(True, DTR_CONTROL_ENABLE, RTS_CONTROL_ENABLE)
            dcb.ByteSize = 8
            dcb.Parity = 0
            dcb.StopBits = 0
            if not self._k32.SetCommState(self._handle, ctypes.byref(dcb)):
                raise OSError(f"SetCommState 失败 (WinError {ctypes.get_last_error()})")

            timeouts = COMMTIMEOUTS(
                ReadIntervalTimeout=40,
                ReadTotalTimeoutMultiplier=0,
                ReadTotalTimeoutConstant=self.timeout_ms,
                WriteTotalTimeoutMultiplier=0,
                WriteTotalTimeoutConstant=self.timeout_ms,
            )
            if not self._k32.SetCommTimeouts(self._handle, ctypes.byref(timeouts)):
                raise OSError(f"SetCommTimeouts 失败 (WinError {ctypes.get_last_error()})")

            self.purge()
        except Exception:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def purge(self) -> None:
        if self._handle is not None:
            self._k32.PurgeComm(self._handle, _PURGE_ALL)

    def write(self, data: bytes) -> int:
        if self._handle is None:
            raise OSError("串口句柄已关闭")
        if not data:
            return 0
        buf = ctypes.create_string_buffer(data, len(data))
        written = ctypes.c_uint32(0)
        ok = self._k32.WriteFile(self._handle, buf, len(data), ctypes.byref(written), None)
        if not ok:
            raise OSError(f"WriteFile 失败 (WinError {ctypes.get_last_error()})")
        return int(written.value)

    def read(self, size: int = 256) -> bytes:
        if self._handle is None:
            raise OSError("串口句柄已关闭")
        if size <= 0:
            return b""
        buf = ctypes.create_string_buffer(size)
        got = ctypes.c_uint32(0)
        ok = self._k32.ReadFile(self._handle, buf, size, ctypes.byref(got), None)
        if not ok:
            raise OSError(f"ReadFile 失败 (WinError {ctypes.get_last_error()})")
        return buf.raw[: got.value]

    def close(self) -> None:
        if self._handle is not None:
            try:
                self._k32.CloseHandle(self._handle)
            finally:
                self._handle = None


def _list_usb_serial_ports() -> List[Dict]:
    """Enumerate active Windows USB VCP COM ports (skips Bluetooth/native ports)."""
    if sys.platform != "win32":
        return []
    import winreg

    active_ports = set()
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DEVICEMAP\SERIALCOMM") as key:
            idx = 0
            while True:
                try:
                    _, val, _ = winreg.EnumValue(key, idx)
                    if isinstance(val, str) and val.upper().startswith("COM"):
                        active_ports.add(val.upper())
                    idx += 1
                except OSError:
                    break
    except OSError:
        return []

    if not active_ports:
        return []

    found: Dict[str, Dict] = {}
    usb_root = r"SYSTEM\CurrentControlSet\Enum\USB"
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, usb_root) as root_key:
            i = 0
            while True:
                try:
                    vid_pid = winreg.EnumKey(root_key, i)
                    i += 1
                except OSError:
                    break
                vid_pid_up = vid_pid.upper()
                try:
                    with winreg.OpenKey(root_key, vid_pid) as dev_key:
                        j = 0
                        while True:
                            try:
                                inst = winreg.EnumKey(dev_key, j)
                                j += 1
                            except OSError:
                                break
                            try:
                                with winreg.OpenKey(dev_key, inst) as inst_key:
                                    desc = ""
                                    for val_name in ("FriendlyName", "DeviceDesc"):
                                        try:
                                            v, _ = winreg.QueryValueEx(inst_key, val_name)
                                            if isinstance(v, str) and v.strip():
                                                desc = v.split(";")[-1].strip()
                                                break
                                        except OSError:
                                            pass
                                    with winreg.OpenKey(inst_key, "Device Parameters") as dp_key:
                                        pname, _ = winreg.QueryValueEx(dp_key, "PortName")
                                        if not isinstance(pname, str):
                                            continue
                                        pname_up = pname.strip().upper()
                                        if pname_up not in active_ports:
                                            continue
                                        low_desc = desc.lower()
                                        if any(h in low_desc for h in _SKIP_USB_HINTS):
                                            continue
                                        score = 1
                                        for rank, pref in enumerate(_BF_USB_PRIORITY_IDS):
                                            if pref in vid_pid_up:
                                                score = 100 - rank
                                                break
                                        if "betaflight" in low_desc or "stm" in low_desc or "at32" in low_desc:
                                            score += 10
                                        prev = found.get(pname_up)
                                        if prev is None or score > prev["priority"]:
                                            found[pname_up] = {
                                                "port": pname_up,
                                                "vid_pid": vid_pid_up,
                                                "desc": desc or vid_pid_up,
                                                "priority": score,
                                            }
                            except OSError:
                                continue
                except OSError:
                    continue
    except OSError:
        return []

    return sorted(found.values(), key=lambda x: (-x["priority"], x["port"]))


# ---------------------------------------------------------------------------
# Flight Controller MSP Operations
# ---------------------------------------------------------------------------


def msp_request(
    ser,
    cmd: int,
    payload: bytes = b"",
    read_timeout_s: float = 0.45,
    expect_reply: bool = True,
) -> bytes:
    """Send one whitelisted MSP command and read its matched reply frame."""
    frame = pack_msp_v1(cmd, payload)
    if hasattr(ser, "purge"):
        try:
            ser.purge()
        except Exception:
            pass
    ser.write(frame)
    if not expect_reply:
        return b""

    buf = bytearray()
    deadline = time.monotonic() + max(0.05, float(read_timeout_s))
    while time.monotonic() < deadline:
        chunk = ser.read(256)
        if chunk:
            buf.extend(chunk)
            while True:
                idx_ok = buf.find(b"$M>")
                idx_err = buf.find(b"$M!")
                cands = [i for i in (idx_ok, idx_err) if i >= 0]
                if not cands:
                    if len(buf) > 2:
                        del buf[:-2]
                    break
                idx = min(cands)
                if idx > 0:
                    del buf[:idx]
                if len(buf) < 6:
                    break
                length = buf[3]
                if len(buf) < 6 + length:
                    break
                frame_bytes = bytes(buf[: 6 + length])
                del buf[: 6 + length]
                rcmd, rpayload, _ = parse_msp_v1(frame_bytes)
                if rcmd == cmd:
                    return rpayload
        else:
            time.sleep(0.01)
    raise MSPError(f"读取 MSP 命令 {cmd} 回复超时")


def _default_open_serial(port: str, baudrate: int = 115200, timeout_ms: int = 250):
    return Win32SerialPort(port, baudrate=baudrate, timeout_ms=timeout_ms)


def probe_fc_on_port(port: str, open_serial_fn: Optional[Callable] = None) -> Optional[Dict]:
    """Probe a single COM port; returns FC info dict if BTFL confirmed, else None."""
    opener = open_serial_fn or _default_open_serial
    with opener(port, 115200, 220) as ser:
        try:
            variant_raw = msp_request(ser, MSP_FC_VARIANT, read_timeout_s=0.35)
        except MSPError:
            return None
        fc_variant = variant_raw.decode("ascii", errors="replace").strip("\x00 ")
        if fc_variant != "BTFL":
            return None

        api_raw = msp_request(ser, MSP_API_VERSION, read_timeout_s=0.35)
        api_version = f"{api_raw[1]}.{api_raw[2]}" if len(api_raw) >= 3 else "unknown"

        ver_raw = msp_request(ser, MSP_FC_VERSION, read_timeout_s=0.35)
        fc_version = f"{ver_raw[0]}.{ver_raw[1]}.{ver_raw[2]}" if len(ver_raw) >= 3 else "unknown"

        board_raw = msp_request(ser, MSP_BOARD_INFO, read_timeout_s=0.35)
        board = parse_board_info(board_raw)

        craft_name = ""
        try:
            name_raw = msp_request(ser, MSP_NAME, read_timeout_s=0.25)
            craft_name = name_raw.decode("utf-8", errors="replace").strip("\x00 ")
        except MSPError:
            pass

        box_ids_raw = b""
        try:
            box_ids_raw = msp_request(ser, MSP_BOXIDS, read_timeout_s=0.35)
        except MSPError:
            pass

        status_raw = msp_request(ser, MSP_STATUS, read_timeout_s=0.35)
        armed = is_armed_from_status(box_ids_raw, status_raw)

        flash_raw = msp_request(ser, MSP_DATAFLASH_SUMMARY, read_timeout_s=0.45)
        flash = parse_dataflash_summary(flash_raw)

        return {
            "port": port,
            "fc_variant": "BTFL",
            "api_version": api_version,
            "fc_version": fc_version,
            "board_id": board["board_id"],
            "target_name": board["target_name"],
            "board_name": board["board_name"],
            "craft_name": craft_name,
            "armed": armed,
            "flash": flash,
        }


def detect_fc(
    list_ports_fn: Optional[Callable[[], List[Dict]]] = None,
    open_serial_fn: Optional[Callable] = None,
) -> Dict:
    """Detect connected Betaflight FC across active USB serial ports."""
    lister = list_ports_fn or _list_usb_serial_ports
    ports = lister()
    busy_ports = []
    for item in ports:
        port_name = item["port"] if isinstance(item, dict) else str(item)
        priority = item.get("priority", 1) if isinstance(item, dict) else 1
        desc = item.get("desc", port_name) if isinstance(item, dict) else port_name
        try:
            fc = probe_fc_on_port(port_name, open_serial_fn=open_serial_fn)
            if fc is not None:
                return {"found": True, "fc": fc, "busy_ports": []}
        except SerialBusyError as e:
            if priority >= 10:
                busy_ports.append({"port": port_name, "desc": desc, "reason": str(e)})
        except OSError:
            continue
    return {"found": False, "fc": None, "busy_ports": busy_ports}


# ---------------------------------------------------------------------------
# BBL Quick Metadata & MSC Removable Drive Scanning / Safe Export / Eject
# ---------------------------------------------------------------------------


def read_bbl_quick_meta(bbl_path: str) -> Dict:
    """Fast scan of BBL header datetime (UTC -> local) and approximate duration via I-frames."""
    size = os.path.getsize(bbl_path)
    meta = {
        "path": bbl_path,
        "name": os.path.basename(bbl_path),
        "size": size,
        "valid": size >= 20480,
        "start_ts": None,
        "has_header_ts": False,
        "start_time_str": "",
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
                        dt_local = dt_utc.astimezone()
                        meta["start_ts"] = dt_local.timestamp()
                        meta["has_header_ts"] = True
                        meta["start_time_str"] = dt_local.strftime("%Y-%m-%d %H:%M:%S")
                    except Exception:
                        pass
                pos = nl + 1

            if meta["valid"]:
                def read_uvb(buf: bytes, idx: int) -> Tuple[int, int]:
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
        mtime = os.path.getmtime(bbl_path)
        meta["start_ts"] = mtime
        meta["start_time_str"] = datetime.datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S")
    return meta


def is_blackbox_file_header(path: str) -> bool:
    """Verify file begins with standard Betaflight Blackbox header."""
    try:
        with open(path, "rb") as f:
            head = f.read(64)
        return b"H Product:Blackbox" in head
    except OSError:
        return False


def scan_msc_drive(root_path: str, volume_label: str = "", total_bytes: int = 0, free_bytes: int = 0) -> Optional[Dict]:
    """Check if a removable drive is a Betaflight Blackbox MSC disk and list valid logs."""
    if not root_path or not os.path.isdir(root_path):
        return None

    candidates = []
    search_dirs = [root_path]
    logs_sub = os.path.join(root_path, "LOGS")
    if os.path.isdir(logs_sub):
        search_dirs.append(logs_sub)

    seen_names = set()
    for d in search_dirs:
        try:
            entries = sorted(os.scandir(d), key=lambda e: e.name.lower())
        except OSError:
            continue
        for ent in entries:
            if not ent.is_file():
                continue
            low = ent.name.lower()
            if os.path.splitext(low)[1] in (".bbl", ".bfl") and ent.name not in seen_names:
                seen_names.add(ent.name)
                candidates.append(ent)

    lbl_up = (volume_label or "").upper()
    has_bf_label = ("BETAFLIGHT" in lbl_up) or ("BTFL" in lbl_up)
    has_bf_names = any(
        re.match(r"^(btfl_(?:all|\d+)|log\d+)\.(bbl|bfl)$", e.name.lower()) for e in candidates
    )
    has_bb_header = any(is_blackbox_file_header(e.path) for e in candidates)

    if not (has_bb_header or (has_bf_label and (total_bytes <= 256 * 1024 * 1024)) or has_bf_names):
        return None

    files = []
    skipped = []
    for ent in candidates:
        low = ent.name.lower()
        if low == "btfl_all.bbl":
            skipped.append({"name": ent.name, "size": ent.stat().st_size, "reason": "虚拟合并视图 btfl_all.bbl"})
            continue
        st_size = ent.stat().st_size
        if st_size < 20480:
            skipped.append({"name": ent.name, "size": st_size, "reason": "空日志(<20KB，未开启录制)"})
            continue
        if not is_blackbox_file_header(ent.path):
            skipped.append({"name": ent.name, "size": st_size, "reason": "非 Betaflight Blackbox 文件头"})
            continue
        meta = read_bbl_quick_meta(ent.path)
        files.append(
            {
                "name": ent.name,
                "size": meta["size"],
                "start_ts": meta["start_ts"],
                "has_header_ts": meta["has_header_ts"],
                "start_time_str": meta["start_time_str"],
                "duration_s": meta["duration_s"],
            }
        )

    files.sort(key=lambda x: x["name"].lower())
    return {
        "drive": os.path.abspath(root_path),
        "volume_label": volume_label,
        "total_bytes": int(total_bytes),
        "free_bytes": int(free_bytes),
        "files": files,
        "skipped": skipped,
    }


def _list_removable_drives() -> List[Dict]:
    """Enumerate Windows removable drives safely (ignores empty card readers)."""
    if sys.platform != "win32":
        return []
    k32 = _get_win32()
    mask = k32.GetLogicalDrives()
    drives = []
    for idx in range(26):
        if not (mask & (1 << idx)):
            continue
        letter = chr(ord("A") + idx)
        root = f"{letter}:\\"
        if k32.GetDriveTypeW(root) != _DRIVE_REMOVABLE:
            continue
        vol_buf = ctypes.create_unicode_buffer(260)
        fs_buf = ctypes.create_unicode_buffer(64)
        serial = ctypes.c_uint32(0)
        max_len = ctypes.c_uint32(0)
        flags = ctypes.c_uint32(0)
        ok = k32.GetVolumeInformationW(
            root,
            vol_buf,
            260,
            ctypes.byref(serial),
            ctypes.byref(max_len),
            ctypes.byref(flags),
            fs_buf,
            64,
        )
        if not ok:
            continue
        free_avail = ctypes.c_uint64(0)
        total_b = ctypes.c_uint64(0)
        free_b = ctypes.c_uint64(0)
        k32.GetDiskFreeSpaceExW(root, ctypes.byref(free_avail), ctypes.byref(total_b), ctypes.byref(free_b))
        drives.append(
            {
                "root": root,
                "label": vol_buf.value.strip(),
                "total_bytes": int(total_b.value),
                "free_bytes": int(free_b.value),
            }
        )
    return drives


def detect_msc_drive(list_drives_fn: Optional[Callable[[], List[Dict]]] = None) -> Optional[Dict]:
    """Scan removable drives and return the first confirmed Betaflight MSC disk."""
    lister = list_drives_fn or _list_removable_drives
    for drv in lister():
        root = drv["root"] if isinstance(drv, dict) else str(drv)
        lbl = drv.get("label", "") if isinstance(drv, dict) else ""
        tb = drv.get("total_bytes", 0) if isinstance(drv, dict) else 0
        fb = drv.get("free_bytes", 0) if isinstance(drv, dict) else 0
        info = scan_msc_drive(root, volume_label=lbl, total_bytes=tb, free_bytes=fb)
        if info is not None:
            return info
    return None


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(131072)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _validate_safe_filename(name: str) -> str:
    if not isinstance(name, str):
        raise ValueError("文件名必须是字符串")
    clean = name.strip()
    if not clean or clean != os.path.basename(clean):
        raise ValueError(f"非法文件名（禁止路径分隔符）: {name}")
    if "/" in clean or "\\" in clean or ".." in clean:
        raise ValueError(f"非法文件名（禁止路径穿越）: {name}")
    if os.path.splitext(clean.lower())[1] not in (".bbl", ".bfl"):
        raise ValueError(f"仅允许导出 .bbl/.bfl 日志文件: {name}")
    return clean


def _find_source_in_msc(drive_root: str, filename: str) -> Optional[str]:
    for cand_dir in (drive_root, os.path.join(drive_root, "LOGS")):
        p = os.path.join(cand_dir, filename)
        if os.path.isfile(p):
            return p
    return None


def export_bbl_files(
    drive_root: str,
    filenames: List[str],
    dest_dir: str,
    msc_info: Optional[Dict] = None,
) -> Dict:
    """Copy checked .bbl files with overwrite protection & SHA-256 dual verification."""
    if not drive_root or not os.path.isdir(drive_root):
        raise RuntimeError("飞控 U 盘已断开或路径不存在")
    if not dest_dir or not isinstance(dest_dir, str) or not os.path.isdir(dest_dir):
        raise ValueError(f"导出目标文件夹不存在: {dest_dir}")

    abs_drive = os.path.normcase(os.path.abspath(drive_root))
    abs_dest = os.path.normcase(os.path.abspath(dest_dir))
    if abs_dest == abs_drive or abs_dest.startswith(abs_drive + os.sep):
        raise ValueError("禁止把日志导回飞控 U 盘自身目录，请选择电脑本地文件夹")

    if not isinstance(filenames, list) or not filenames:
        raise ValueError("请至少勾选 1 个有效的 .bbl 日志文件")

    allowed_set = None
    if msc_info is not None:
        allowed_set = {f["name"]: f for f in msc_info.get("files", [])}

    results = []
    copied_count = 0
    renamed_count = 0
    skipped_count = 0

    for raw_name in filenames:
        fn = _validate_safe_filename(raw_name)
        if allowed_set is not None and fn not in allowed_set:
            raise ValueError(f"文件 {fn} 不在有效黑匣子清单中")
        src_path = _find_source_in_msc(drive_root, fn)
        if not src_path:
            raise RuntimeError(f"在飞控 U 盘上找不到 {fn}")
        if not is_blackbox_file_header(src_path):
            raise RuntimeError(f"源文件 {fn} 不是有效的 Blackbox 日志")

        meta = allowed_set.get(fn) if allowed_set else None
        if meta is None:
            meta = read_bbl_quick_meta(src_path)

        tmp_path = os.path.join(dest_dir, f".tmp_fc_{uuid.uuid4().hex[:10]}.part")
        src_hasher = hashlib.sha256()
        src_bytes = 0
        try:
            with open(src_path, "rb") as sf, open(tmp_path, "wb") as tf:
                while True:
                    chunk = sf.read(131072)
                    if not chunk:
                        break
                    src_hasher.update(chunk)
                    tf.write(chunk)
                    src_bytes += len(chunk)
                tf.flush()
                os.fsync(tf.fileno())
            src_sha = src_hasher.hexdigest()

            # Read back the written temp file to guarantee bit-exact disk integrity
            dst_sha = _sha256_file(tmp_path)
            dst_bytes = os.path.getsize(tmp_path)
            if dst_bytes != src_bytes or dst_sha != src_sha:
                raise RuntimeError(f"{fn} 拷贝完整性校验失败（SHA-256 不一致），已取消写入")

            target_path = os.path.join(dest_dir, fn)
            if not os.path.exists(target_path):
                os.replace(tmp_path, target_path)
                copied_count += 1
                results.append(
                    {
                        "source_name": fn,
                        "dest_name": fn,
                        "dest_path": target_path,
                        "size": dst_bytes,
                        "sha256": dst_sha,
                        "action": "copied",
                    }
                )
                continue

            # Target filename already exists: deduplicate identical content, rename otherwise
            existing_size = os.path.getsize(target_path)
            if existing_size == dst_bytes and _sha256_file(target_path) == dst_sha:
                os.remove(tmp_path)
                skipped_count += 1
                results.append(
                    {
                        "source_name": fn,
                        "dest_name": fn,
                        "dest_path": target_path,
                        "size": dst_bytes,
                        "sha256": dst_sha,
                        "action": "skipped_duplicate",
                    }
                )
                continue

            stem, ext = os.path.splitext(fn)
            ts_tag = ""
            if meta.get("has_header_ts") and meta.get("start_ts") is not None:
                ts_tag = datetime.datetime.fromtimestamp(meta["start_ts"]).strftime("%Y%m%d_%H%M%S")

            chosen_path = None
            duplicate_existing = None
            cand_names = []
            if ts_tag:
                cand_names.append(f"{stem}_{ts_tag}{ext}")
                for seq in range(2, 100):
                    cand_names.append(f"{stem}_{ts_tag}_{seq:02d}{ext}")
            else:
                for seq in range(2, 200):
                    cand_names.append(f"{stem}_{seq:02d}{ext}")

            for cname in cand_names:
                cpath = os.path.join(dest_dir, cname)
                if not os.path.exists(cpath):
                    chosen_path = cpath
                    break
                if os.path.getsize(cpath) == dst_bytes and _sha256_file(cpath) == dst_sha:
                    duplicate_existing = cpath
                    break

            if duplicate_existing is not None:
                os.remove(tmp_path)
                skipped_count += 1
                results.append(
                    {
                        "source_name": fn,
                        "dest_name": os.path.basename(duplicate_existing),
                        "dest_path": duplicate_existing,
                        "size": dst_bytes,
                        "sha256": dst_sha,
                        "action": "skipped_duplicate",
                    }
                )
            elif chosen_path is not None:
                os.replace(tmp_path, chosen_path)
                renamed_count += 1
                results.append(
                    {
                        "source_name": fn,
                        "dest_name": os.path.basename(chosen_path),
                        "dest_path": chosen_path,
                        "size": dst_bytes,
                        "sha256": dst_sha,
                        "action": "renamed_copied",
                    }
                )
            else:
                raise RuntimeError(f"无法为 {fn} 生成唯一导出文件名")
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise

    verified_count = len(results)
    return {
        "ok": True,
        "dest_dir": os.path.abspath(dest_dir),
        "copied_count": copied_count,
        "renamed_count": renamed_count,
        "skipped_count": skipped_count,
        "verified_count": verified_count,
        "files": results,
    }


def _win32_eject_volume(drive_letter: str, retry_count: int = 3, retry_delay_s: float = 0.3) -> None:
    """Lock volume with short retries, dismount, and eject removable storage on Windows."""
    k32 = _get_win32()
    vol_path = f"\\\\.\\{drive_letter}:"
    h = k32.CreateFileW(
        vol_path,
        _GENERIC_READ | _GENERIC_WRITE,
        _FILE_SHARE_READ | _FILE_SHARE_WRITE,
        None,
        _OPEN_EXISTING,
        0,
        None,
    )
    if not h or h == _INVALID_HANDLE_VALUE:
        err = ctypes.get_last_error()
        raise RuntimeError(f"无法打开飞控 U 盘卷句柄 (WinError {err})")

    try:
        dummy = ctypes.c_uint32(0)
        locked = False
        attempts = max(1, int(retry_count))
        for attempt in range(attempts):
            if k32.DeviceIoControl(h, _FSCTL_LOCK_VOLUME, None, 0, None, 0, ctypes.byref(dummy), None):
                locked = True
                break
            if attempt + 1 < attempts:
                time.sleep(max(0.05, float(retry_delay_s)))

        if not locked:
            raise RuntimeError(
                "无法锁定飞控 U 盘（可能正被资源管理器或杀毒软件占用，请关闭该盘符窗口后重试，或在 Windows 右下角安全弹出）"
            )

        k32.DeviceIoControl(h, _FSCTL_DISMOUNT_VOLUME, None, 0, None, 0, ctypes.byref(dummy), None)
        prevent = ctypes.c_ubyte(0)
        k32.DeviceIoControl(
            h,
            _IOCTL_STORAGE_MEDIA_REMOVAL,
            ctypes.byref(prevent),
            ctypes.sizeof(prevent),
            None,
            0,
            ctypes.byref(dummy),
            None,
        )
        ok_eject = k32.DeviceIoControl(h, _IOCTL_STORAGE_EJECT_MEDIA, None, 0, None, 0, ctypes.byref(dummy), None)
        if not ok_eject:
            err = ctypes.get_last_error()
            raise RuntimeError(f"发送安全弹出指令失败 (WinError {err})，请关闭相关窗口或从系统托盘弹出")
    finally:
        k32.CloseHandle(h)


def eject_msc_drive(
    drive_root: str,
    eject_handle_fn: Optional[Callable[[str, int, float], None]] = None,
    retry_count: int = 3,
    retry_delay_s: float = 0.3,
) -> Dict:
    """Safely lock, dismount, and eject a confirmed Betaflight MSC drive."""
    if not drive_root or not isinstance(drive_root, str):
        raise ValueError("请提供有效的飞控 U 盘路径")
    m = re.match(r"^([A-Za-z]):", drive_root.strip())
    if not m and eject_handle_fn is None:
        raise ValueError(f"无效的 Windows 盘符路径: {drive_root}")
    letter = m.group(1).upper() if m else drive_root
    fn = eject_handle_fn or _win32_eject_volume
    fn(letter, retry_count, retry_delay_s)
    return {
        "ok": True,
        "ejected": True,
        "drive": drive_root,
        "hint": "飞控 U 盘已安全弹出。若 3 秒内未自动切换回飞控串口模式，请物理拔插一次 USB 数据线。",
    }


# ---------------------------------------------------------------------------
# Stateful Manager (Thread-Safe + Dependency Injectable)
# ---------------------------------------------------------------------------


class FCBlackboxManager:
    """Coordinates FC detection, MSC transition, safe export, and flash erase polling."""

    def __init__(
        self,
        list_ports_fn: Optional[Callable[[], List[Dict]]] = None,
        open_serial_fn: Optional[Callable] = None,
        list_drives_fn: Optional[Callable[[], List[Dict]]] = None,
        eject_fn: Optional[Callable[[str, int, float], None]] = None,
        erase_initial_delay_s: float = 0.5,
        erase_poll_interval_s: float = 0.5,
        erase_false_ready_timeout_s: float = 5.0,
        erase_max_duration_s: float = 90.0,
        eject_retry_count: int = 3,
        eject_retry_delay_s: float = 0.3,
    ):
        self._lock = threading.Lock()
        self._list_ports_fn = list_ports_fn
        self._open_serial_fn = open_serial_fn
        self._list_drives_fn = list_drives_fn
        self._eject_fn = eject_fn
        self._erase_initial_delay_s = float(erase_initial_delay_s)
        self._erase_poll_interval_s = float(erase_poll_interval_s)
        self._erase_false_ready_timeout_s = float(erase_false_ready_timeout_s)
        self._erase_max_duration_s = float(erase_max_duration_s)
        self._eject_retry_count = int(eject_retry_count)
        self._eject_retry_delay_s = float(eject_retry_delay_s)

        self._erase_state: Dict = {"status": "idle"}
        self._last_export: Optional[Dict] = None
        self._erase_thread: Optional[threading.Thread] = None

    def _get_last_export_copy(self) -> Optional[Dict]:
        with self._lock:
            return dict(self._last_export) if self._last_export else None

    def get_status(self, ack_erase: bool = False) -> Dict:
        with self._lock:
            es = dict(self._erase_state)
            if ack_erase and es.get("status") in ("done", "error"):
                self._erase_state = {"status": "idle"}
                es = {"status": "idle"}
            last_exp = dict(self._last_export) if self._last_export else None

        st = es.get("status", "idle")
        if st == "erasing":
            return {"state": "erasing", "erase": es, "last_export": last_exp}
        if st == "done":
            return {"state": "erase_done", "erase": es, "last_export": last_exp}
        if st == "error":
            return {"state": "erase_error", "erase": es, "last_export": last_exp}

        msc = detect_msc_drive(list_drives_fn=self._list_drives_fn)
        if msc is not None:
            return {"state": "msc_mounted", "msc": msc, "last_export": last_exp}

        fc_res = detect_fc(list_ports_fn=self._list_ports_fn, open_serial_fn=self._open_serial_fn)
        if fc_res["found"]:
            return {"state": "fc_connected", "fc": fc_res["fc"], "last_export": last_exp}
        if fc_res["busy_ports"]:
            bp = fc_res["busy_ports"][0]
            return {
                "state": "busy",
                "busy_ports": fc_res["busy_ports"],
                "message": bp["reason"],
                "last_export": last_exp,
            }
        return {"state": "idle", "last_export": last_exp}

    def enter_msc(self, expected_port: Optional[str] = None) -> Dict:
        with self._lock:
            if self._erase_state.get("status") == "erasing":
                raise BusyConflictError("正在擦除黑匣子闪存，禁止切换 U 盘模式")

            port = expected_port.strip() if isinstance(expected_port, str) and expected_port.strip() else ""
            if not port:
                det = detect_fc(list_ports_fn=self._list_ports_fn, open_serial_fn=self._open_serial_fn)
                if not det["found"]:
                    if det["busy_ports"]:
                        raise SerialBusyError(det["busy_ports"][0]["reason"])
                    raise RuntimeError("未检测到已连接的 Betaflight 飞控串口")
                fc = det["fc"]
                port = fc["port"]
            else:
                fc = probe_fc_on_port(port, open_serial_fn=self._open_serial_fn)
                if fc is None:
                    raise RuntimeError(f"串口 {port} 不是 Betaflight 飞控或未响应")

            if fc["armed"]:
                raise RuntimeError("检测到飞控处于解锁状态，禁止进入 U 盘模式")
            if not fc["flash"]["supported"]:
                raise RuntimeError("当前飞控未启用板载黑匣子闪存（无法使用 U 盘模式）")

            opener = self._open_serial_fn or _default_open_serial
            with opener(port, 115200, 220) as ser:
                try:
                    # Brief wait for reboot ACK; USB CDC often disconnects immediately on reboot
                    msp_request(ser, MSP_REBOOT, bytes([MSP_REBOOT_MSC]), read_timeout_s=0.30)
                except MSPError as e:
                    if "拒绝" in str(e):
                        raise
                except OSError:
                    pass

        return {
            "ok": True,
            "state": "waiting_msc",
            "port": port,
            "message": f"已向飞控 ({port}) 发送 U 盘模式指令，正在等待 Windows 识别盘符...",
        }

    def export_selected(self, drive: str, filenames: List[str], dest_dir: str) -> Dict:
        if not isinstance(drive, str) or not drive.strip():
            raise ValueError("缺少飞控 U 盘路径")
        msc = detect_msc_drive(list_drives_fn=self._list_drives_fn)
        if msc is None:
            raise RuntimeError("未检测到已挂载的飞控 U 盘，请先进入 U 盘模式")
        if os.path.normcase(os.path.abspath(msc["drive"])) != os.path.normcase(os.path.abspath(drive)):
            raise ValueError(f"指定盘符 {drive} 不是当前已识别的飞控 U 盘 ({msc['drive']})")

        res = export_bbl_files(msc["drive"], filenames, dest_dir, msc_info=msc)
        now = datetime.datetime.now()
        with self._lock:
            self._last_export = {
                "timestamp": now.timestamp(),
                "time_str": now.strftime("%H:%M:%S"),
                "dest_dir": res["dest_dir"],
                "copied_count": res["copied_count"],
                "renamed_count": res["renamed_count"],
                "skipped_count": res["skipped_count"],
                "verified_count": res["verified_count"],
                "files": [f["dest_name"] for f in res["files"]],
            }
            res["last_export"] = dict(self._last_export)
        return res

    def eject_msc(self, drive: str) -> Dict:
        if not isinstance(drive, str) or not drive.strip():
            raise ValueError("缺少飞控 U 盘路径")
        msc = detect_msc_drive(list_drives_fn=self._list_drives_fn)
        if msc is None:
            raise RuntimeError("未检测到已挂载的飞控 U 盘")
        if os.path.normcase(os.path.abspath(msc["drive"])) != os.path.normcase(os.path.abspath(drive)):
            raise ValueError(f"指定盘符 {drive} 不是当前已识别的飞控 U 盘 ({msc['drive']})")
        return eject_msc_drive(
            msc["drive"],
            eject_handle_fn=self._eject_fn,
            retry_count=self._eject_retry_count,
            retry_delay_s=self._eject_retry_delay_s,
        )

    def start_erase_flash(self, confirm: bool, expected_port: str) -> Dict:
        if confirm is not True:
            raise ValueError("必须明确勾选二次确认 (confirm=true) 后才能擦除黑匣子闪存")
        if not isinstance(expected_port, str) or not expected_port.strip():
            raise ValueError("缺少目标飞控串口号 expected_port")
        port = expected_port.strip()

        with self._lock:
            if self._erase_state.get("status") == "erasing":
                raise BusyConflictError("当前正在擦除黑匣子闪存，请等待完成")

            fc = probe_fc_on_port(port, open_serial_fn=self._open_serial_fn)
            if fc is None:
                raise RuntimeError(f"无法在串口 {port} 确认 Betaflight 飞控身份，已拒绝擦除")
            if fc["armed"]:
                raise RuntimeError("安全拦截：飞控当前处于解锁状态，禁止擦除黑匣子闪存")
            if not fc["flash"]["supported"]:
                raise RuntimeError("当前飞控未启用板载黑匣子闪存")
            if not fc["flash"]["ready"]:
                raise RuntimeError("飞控闪存正忙，请稍候重试")
            if fc["flash"]["used_bytes"] <= 0:
                raise RuntimeError("黑匣子闪存已是空盘 (0 B)，无需重复擦除")

            opener = self._open_serial_fn or _default_open_serial
            with opener(port, 115200, 300) as ser:
                try:
                    msp_request(ser, MSP_DATAFLASH_ERASE, b"", read_timeout_s=0.35)
                except MSPError as e:
                    if "拒绝" in str(e):
                        raise
                    # Some targets start erasing immediately without sending a timely reply

            now_mono = time.monotonic()
            self._erase_state = {
                "status": "erasing",
                "port": port,
                "total_bytes": fc["flash"]["total_bytes"],
                "initial_used_bytes": fc["flash"]["used_bytes"],
                "current_used_bytes": fc["flash"]["used_bytes"],
                "ready": False,
                "elapsed_s": 0.0,
                "poll_count": 0,
                "message": "已发送擦除指令，正在清空黑匣子闪存（请勿拔掉 USB）...",
                "error": None,
            }
            th = threading.Thread(
                target=self._erase_poll_worker,
                args=(port, now_mono),
                daemon=True,
            )
            self._erase_thread = th
            th.start()
            return {"ok": True, "state": "erasing", "erase": dict(self._erase_state)}

    def _erase_poll_worker(self, port: str, start_mono: float) -> None:
        if self._erase_initial_delay_s > 0:
            time.sleep(self._erase_initial_delay_s)

        opener = self._open_serial_fn or _default_open_serial
        false_ready_since: Optional[float] = None
        busy_err = 0
        last_transient_err = ""
        poll_count = 0

        while True:
            elapsed = time.monotonic() - start_mono
            if elapsed > self._erase_max_duration_s:
                err_tail = f"（最后串口状态: {last_transient_err}）" if last_transient_err else ""
                with self._lock:
                    self._erase_state.update(
                        {
                            "status": "error",
                            "elapsed_s": round(elapsed, 1),
                            "error": f"擦除超时（超过 {int(self._erase_max_duration_s)} 秒未归零）{err_tail}，请重新连接飞控核对闪存状态",
                            "message": "擦除超时",
                        }
                    )
                return

            poll_count += 1
            try:
                with opener(port, 115200, 300) as ser:
                    raw = msp_request(ser, MSP_DATAFLASH_SUMMARY, read_timeout_s=0.45)
                summary = parse_dataflash_summary(raw)
                busy_err = 0
                last_transient_err = ""
            except SerialBusyError as e:
                busy_err += 1
                if busy_err >= 6:
                    with self._lock:
                        self._erase_state.update(
                            {
                                "status": "error",
                                "elapsed_s": round(elapsed, 1),
                                "poll_count": poll_count,
                                "error": f"擦除轮询期间串口被其他程序占用: {e}",
                                "message": "串口被占用",
                            }
                        )
                    return
                with self._lock:
                    self._erase_state.update(
                        {
                            "elapsed_s": round(elapsed, 1),
                            "poll_count": poll_count,
                            "message": f"串口正忙，正在等待重新探测 ({round(elapsed, 1)}s)...",
                        }
                    )
                time.sleep(self._erase_poll_interval_s)
                continue
            except (OSError, MSPError) as e:
                false_ready_since = None
                busy_err = 0
                last_transient_err = str(e)
                with self._lock:
                    self._erase_state.update(
                        {
                            "elapsed_s": round(elapsed, 1),
                            "poll_count": poll_count,
                            "message": f"闪存芯片全片擦除中（擦除期间串口暂时无响应属正常现象，已耗时 {round(elapsed, 1)}s，请勿拔掉 USB）...",
                        }
                    )
                time.sleep(self._erase_poll_interval_s)
                continue

            if summary["ready"] and summary["used_bytes"] == 0:
                with self._lock:
                    self._erase_state.update(
                        {
                            "status": "done",
                            "ready": True,
                            "current_used_bytes": 0,
                            "total_bytes": summary["total_bytes"],
                            "elapsed_s": round(elapsed, 1),
                            "poll_count": poll_count,
                            "error": None,
                            "message": "黑匣子闪存已完全清空 (0 B)，现在可以安全拔掉 USB",
                        }
                    )
                return

            if summary["ready"] and summary["used_bytes"] > 0:
                if false_ready_since is None:
                    false_ready_since = time.monotonic()
                elif (time.monotonic() - false_ready_since) >= self._erase_false_ready_timeout_s:
                    with self._lock:
                        self._erase_state.update(
                            {
                                "status": "error",
                                "ready": True,
                                "current_used_bytes": summary["used_bytes"],
                                "elapsed_s": round(elapsed, 1),
                                "poll_count": poll_count,
                                "error": "闪存持续显示就绪但已用容量未归零，擦除未生效，请检查飞控供电/解锁状态后重试",
                                "message": "擦除未生效",
                            }
                        )
                    return
            else:
                false_ready_since = None

            with self._lock:
                self._erase_state.update(
                    {
                        "status": "erasing",
                        "ready": bool(summary["ready"]),
                        "current_used_bytes": int(summary["used_bytes"]),
                        "total_bytes": int(summary["total_bytes"]),
                        "elapsed_s": round(elapsed, 1),
                        "poll_count": poll_count,
                        "message": f"正在擦除板载闪存... 已耗时 {round(elapsed, 1)}s",
                    }
                )

            time.sleep(self._erase_poll_interval_s)


fc_manager = FCBlackboxManager()
