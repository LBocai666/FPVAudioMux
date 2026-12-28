//! Serial port abstraction, Win32 zero-dependency USB VCP implementation, and
//! Betaflight MSP v1 flight controller detection.

use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::error::{FcError, Result};
use crate::msp::{
    DataflashSummary, MspCommand, is_armed_from_status, pack_msp_v1, parse_board_info,
    parse_dataflash_summary, parse_msp_v1,
};

pub const DCB_FBINARY_MASK: u32 = 1 << 0;
pub const DCB_FDTR_SHIFT: u32 = 4;
pub const DTR_CONTROL_DISABLE: u32 = 0;
pub const DTR_CONTROL_ENABLE: u32 = 1;
pub const DTR_CONTROL_HANDSHAKE: u32 = 2;

pub const DCB_FRTS_SHIFT: u32 = 12;
pub const RTS_CONTROL_DISABLE: u32 = 0;
pub const RTS_CONTROL_ENABLE: u32 = 1;
pub const RTS_CONTROL_HANDSHAKE: u32 = 2;
pub const RTS_CONTROL_TOGGLE: u32 = 3;

/// Pack Win32 `DCB::_bitfield` explicitly (binary=true, DTR=enable, RTS=enable => `0x1011`).
#[inline]
pub const fn build_dcb_bitfields(binary: bool, dtr_control: u32, rts_control: u32) -> u32 {
    let mut val = 0u32;
    if binary {
        val |= DCB_FBINARY_MASK;
    }
    val |= (dtr_control & 0x3) << DCB_FDTR_SHIFT;
    val |= (rts_control & 0x3) << DCB_FRTS_SHIFT;
    val
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsbSerialPortInfo {
    pub port: String,
    pub vid_pid: String,
    pub desc: String,
    pub priority: i32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BusyPortInfo {
    pub port: String,
    pub desc: String,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FcInfo {
    pub port: String,
    pub fc_variant: String,
    pub api_version: String,
    pub fc_version: String,
    pub board_id: String,
    pub target_name: String,
    pub board_name: String,
    pub craft_name: String,
    pub armed: bool,
    pub flash: DataflashSummary,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetectFcResult {
    pub found: bool,
    pub fc: Option<FcInfo>,
    pub busy_ports: Vec<BusyPortInfo>,
}

/// Abstract serial port trait enabling 100% hardware-free Mock testing.
pub trait SerialPort: Send {
    fn purge(&mut self) {}
    fn write(&mut self, data: &[u8]) -> Result<usize>;
    fn read(&mut self, buf: &mut [u8]) -> Result<usize>;
}

/// Abstract serial enumerator & opener trait enabling 100% hardware-free Mock testing.
pub trait SerialBackend: Send + Sync {
    fn list_usb_ports(&self) -> Vec<UsbSerialPortInfo>;
    fn open_port(&self, port: &str, baudrate: u32, timeout_ms: u32) -> Result<Box<dyn SerialPort>>;
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Send one compile-time whitelisted MSP v1 command and read its matched reply frame.
pub fn msp_request(
    ser: &mut dyn SerialPort,
    cmd: MspCommand,
    read_timeout: Duration,
    expect_reply: bool,
) -> Result<Vec<u8>> {
    let frame = pack_msp_v1(cmd);
    ser.purge();
    ser.write(&frame)?;
    if !expect_reply {
        return Ok(Vec::new());
    }

    let expected_code = cmd.code();
    let mut buf: Vec<u8> = Vec::with_capacity(256);
    let mut chunk = [0u8; 256];
    let deadline = Instant::now() + read_timeout.max(Duration::from_millis(50));

    while Instant::now() < deadline {
        let got = ser.read(&mut chunk)?;
        if got > 0 {
            buf.extend_from_slice(&chunk[..got]);
            loop {
                let idx_ok = find_subslice(&buf, b"$M>");
                let idx_err = find_subslice(&buf, b"$M!");
                let idx = match (idx_ok, idx_err) {
                    (Some(o), Some(e)) => Some(o.min(e)),
                    (Some(o), None) => Some(o),
                    (None, Some(e)) => Some(e),
                    (None, None) => None,
                };
                let Some(idx) = idx else {
                    if buf.len() > 2 {
                        let drain_n = buf.len() - 2;
                        buf.drain(..drain_n);
                    }
                    break;
                };
                if idx > 0 {
                    buf.drain(..idx);
                }
                if buf.len() < 6 {
                    break;
                }
                let length = buf[3] as usize;
                if buf.len() < 6 + length {
                    break;
                }
                let frame_bytes: Vec<u8> = buf.drain(..6 + length).collect();
                let (rcmd, rpayload) = parse_msp_v1(&frame_bytes, None)?;
                if rcmd == expected_code {
                    return Ok(rpayload);
                }
            }
        } else {
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    Err(FcError::Msp(format!(
        "读取 MSP 命令 {expected_code} 回复超时"
    )))
}

/// Probe a single COM port; stops immediately after `MSP_FC_VARIANT` if not `"BTFL"`.
pub fn probe_fc_on_port(backend: &dyn SerialBackend, port: &str) -> Result<Option<FcInfo>> {
    let mut ser = backend.open_port(port, 115_200, 220)?;
    let variant_raw = match msp_request(
        ser.as_mut(),
        MspCommand::FcVariant,
        Duration::from_millis(350),
        true,
    ) {
        Ok(v) => v,
        Err(FcError::Msp(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    let fc_variant = String::from_utf8_lossy(&variant_raw)
        .trim_matches(|c: char| c == '\0' || c == ' ')
        .to_string();
    if fc_variant != "BTFL" {
        return Ok(None);
    }

    let api_raw = msp_request(
        ser.as_mut(),
        MspCommand::ApiVersion,
        Duration::from_millis(350),
        true,
    )?;
    let api_version = if api_raw.len() >= 3 {
        format!("{}.{}", api_raw[1], api_raw[2])
    } else {
        "unknown".into()
    };

    let ver_raw = msp_request(
        ser.as_mut(),
        MspCommand::FcVersion,
        Duration::from_millis(350),
        true,
    )?;
    let fc_version = if ver_raw.len() >= 3 {
        format!("{}.{}.{}", ver_raw[0], ver_raw[1], ver_raw[2])
    } else {
        "unknown".into()
    };

    let board_raw = msp_request(
        ser.as_mut(),
        MspCommand::BoardInfo,
        Duration::from_millis(350),
        true,
    )?;
    let board = parse_board_info(&board_raw);

    let craft_name = msp_request(
        ser.as_mut(),
        MspCommand::Name,
        Duration::from_millis(250),
        true,
    )
    .map(|raw| {
        String::from_utf8_lossy(&raw)
            .trim_matches(|c: char| c == '\0' || c == ' ')
            .to_string()
    })
    .unwrap_or_default();

    let box_ids_raw = msp_request(
        ser.as_mut(),
        MspCommand::BoxIds,
        Duration::from_millis(350),
        true,
    )
    .unwrap_or_default();

    let status_raw = msp_request(
        ser.as_mut(),
        MspCommand::Status,
        Duration::from_millis(350),
        true,
    )?;
    let armed = is_armed_from_status(&box_ids_raw, &status_raw)?;

    let flash_raw = msp_request(
        ser.as_mut(),
        MspCommand::DataflashSummary,
        Duration::from_millis(450),
        true,
    )?;
    let flash = parse_dataflash_summary(&flash_raw)?;

    Ok(Some(FcInfo {
        port: port.to_string(),
        fc_variant: "BTFL".into(),
        api_version,
        fc_version,
        board_id: board.board_id,
        target_name: board.target_name,
        board_name: board.board_name,
        craft_name,
        armed,
        flash,
    }))
}

/// Detect connected Betaflight FC across active USB serial ports.
pub fn detect_fc(backend: &dyn SerialBackend) -> DetectFcResult {
    let ports = backend.list_usb_ports();
    let mut busy_ports = Vec::new();
    for item in ports {
        match probe_fc_on_port(backend, &item.port) {
            Ok(Some(fc)) => {
                return DetectFcResult {
                    found: true,
                    fc: Some(fc),
                    busy_ports: Vec::new(),
                };
            }
            Ok(None) => continue,
            Err(FcError::SerialBusy(reason)) => {
                if item.priority >= 10 {
                    busy_ports.push(BusyPortInfo {
                        port: item.port,
                        desc: item.desc,
                        reason,
                    });
                }
            }
            Err(FcError::Io(_)) | Err(FcError::Msp(_)) => continue,
            Err(_) => continue,
        }
    }
    DetectFcResult {
        found: false,
        fc: None,
        busy_ports,
    }
}

// ---------------------------------------------------------------------------
// Win32 Native Implementation (only invoked on explicit user click in GUI)
// ---------------------------------------------------------------------------

#[cfg(windows)]
pub mod win32 {
    use std::collections::{HashMap, HashSet};
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::ptr;

    use windows_sys::Win32::Devices::Communication::{
        COMMTIMEOUTS, DCB, GetCommState, PURGE_RXABORT, PURGE_RXCLEAR, PURGE_TXABORT,
        PURGE_TXCLEAR, PurgeComm, SetCommState, SetCommTimeouts,
    };
    use windows_sys::Win32::Foundation::{
        CloseHandle, ERROR_ACCESS_DENIED, ERROR_NO_MORE_ITEMS, ERROR_SHARING_VIOLATION,
        GENERIC_READ, GENERIC_WRITE, GetLastError, HANDLE, INVALID_HANDLE_VALUE,
    };
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, OPEN_EXISTING, ReadFile, WriteFile,
    };
    use windows_sys::Win32::System::Registry::{
        HKEY, HKEY_LOCAL_MACHINE, KEY_READ, REG_EXPAND_SZ, REG_SZ, RegCloseKey, RegEnumKeyExW,
        RegEnumValueW, RegOpenKeyExW, RegQueryValueExW,
    };

    use super::{
        DTR_CONTROL_ENABLE, RTS_CONTROL_ENABLE, SerialBackend, SerialPort, UsbSerialPortInfo,
        build_dcb_bitfields,
    };
    use crate::error::{FcError, Result};

    const BF_USB_PRIORITY_IDS: [&str; 4] = [
        "VID_0483&PID_5740",
        "VID_2E3C&PID_5740",
        "VID_0483&PID_374B",
        "VID_26AC&PID_0011",
    ];
    const SKIP_USB_HINTS: [&str; 3] = ["bluetooth", "bth", "modem"];

    fn to_wide_null(s: &str) -> Vec<u16> {
        OsStr::new(s).encode_wide().chain(Some(0)).collect()
    }

    fn wide_to_string(buf: &[u16]) -> String {
        let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        String::from_utf16_lossy(&buf[..len])
    }

    struct RegKeyGuard(HKEY);
    impl Drop for RegKeyGuard {
        fn drop(&mut self) {
            // SAFETY: handle opened via RegOpenKeyExW and owned exclusively by this guard.
            unsafe {
                RegCloseKey(self.0);
            }
        }
    }

    fn reg_open(root: HKEY, subkey: &str) -> Option<RegKeyGuard> {
        let wide = to_wide_null(subkey);
        let mut h: HKEY = ptr::null_mut();
        // SAFETY: wide is null-terminated UTF-16; h receives opened key on ERROR_SUCCESS (0).
        let rc = unsafe { RegOpenKeyExW(root, wide.as_ptr(), 0, KEY_READ, &mut h) };
        if rc == 0 { Some(RegKeyGuard(h)) } else { None }
    }

    fn reg_query_string(h: HKEY, name: &str) -> Option<String> {
        let wname = to_wide_null(name);
        let mut typ: u32 = 0;
        let mut bytes_len: u32 = 0;
        // SAFETY: querying required byte length first.
        let rc = unsafe {
            RegQueryValueExW(
                h,
                wname.as_ptr(),
                ptr::null_mut(),
                &mut typ,
                ptr::null_mut(),
                &mut bytes_len,
            )
        };
        if rc != 0 || (typ != REG_SZ && typ != REG_EXPAND_SZ) || bytes_len == 0 {
            return None;
        }
        let mut wbuf = vec![0u16; (bytes_len as usize).div_ceil(2) + 1];
        let mut blen = (wbuf.len() * 2) as u32;
        // SAFETY: wbuf is sized >= bytes_len bytes.
        let rc2 = unsafe {
            RegQueryValueExW(
                h,
                wname.as_ptr(),
                ptr::null_mut(),
                &mut typ,
                wbuf.as_mut_ptr() as *mut u8,
                &mut blen,
            )
        };
        if rc2 != 0 {
            return None;
        }
        Some(wide_to_string(&wbuf))
    }

    fn reg_enum_subkeys(h: HKEY) -> Vec<String> {
        let mut out = Vec::new();
        let mut idx: u32 = 0;
        let mut name_buf = vec![0u16; 260];
        loop {
            let mut nlen = name_buf.len() as u32;
            // SAFETY: buffers are valid and null pointers passed for unused out params.
            let rc = unsafe {
                RegEnumKeyExW(
                    h,
                    idx,
                    name_buf.as_mut_ptr(),
                    &mut nlen,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                )
            };
            if rc == ERROR_NO_MORE_ITEMS {
                break;
            }
            if rc == 0 {
                out.push(String::from_utf16_lossy(&name_buf[..nlen as usize]));
            }
            idx += 1;
        }
        out
    }

    pub struct Win32SerialPort {
        handle: HANDLE,
    }

    // SAFETY: Windows file/COM HANDLE can be safely moved across threads when access is exclusive.
    unsafe impl Send for Win32SerialPort {}

    impl Win32SerialPort {
        pub fn open(port: &str, baudrate: u32, timeout_ms: u32) -> Result<Self> {
            let dev_path = to_wide_null(&format!(r"\\.\{port}"));
            // SAFETY: Win32 CreateFileW with null-terminated wide device path.
            let h = unsafe {
                CreateFileW(
                    dev_path.as_ptr(),
                    GENERIC_READ | GENERIC_WRITE,
                    0,
                    ptr::null(),
                    OPEN_EXISTING,
                    0,
                    ptr::null_mut(),
                )
            };
            if h.is_null() || h == INVALID_HANDLE_VALUE {
                // SAFETY: GetLastError has no preconditions.
                let err = unsafe { GetLastError() };
                if err == ERROR_ACCESS_DENIED || err == ERROR_SHARING_VIOLATION {
                    return Err(FcError::SerialBusy(format!(
                        "串口 {port} 已被占用（请先关闭 Betaflight 地面站或关闭其「自动连接」后再重试）"
                    )));
                }
                return Err(FcError::Io(format!("无法打开串口 {port} (WinError {err})")));
            }

            let mut sp = Self { handle: h };
            // SAFETY: valid open COM handle & properly sized DCB/COMMTIMEOUTS structs.
            unsafe {
                let mut dcb: DCB = std::mem::zeroed();
                dcb.DCBlength = std::mem::size_of::<DCB>() as u32;
                if GetCommState(sp.handle, &mut dcb) == 0 {
                    let err = GetLastError();
                    return Err(FcError::Io(format!("GetCommState 失败 (WinError {err})")));
                }
                dcb.BaudRate = baudrate;
                dcb._bitfield = build_dcb_bitfields(true, DTR_CONTROL_ENABLE, RTS_CONTROL_ENABLE);
                dcb.ByteSize = 8;
                dcb.Parity = 0;
                dcb.StopBits = 0;
                if SetCommState(sp.handle, &dcb) == 0 {
                    let err = GetLastError();
                    return Err(FcError::Io(format!("SetCommState 失败 (WinError {err})")));
                }

                let timeouts = COMMTIMEOUTS {
                    ReadIntervalTimeout: 40,
                    ReadTotalTimeoutMultiplier: 0,
                    ReadTotalTimeoutConstant: timeout_ms,
                    WriteTotalTimeoutMultiplier: 0,
                    WriteTotalTimeoutConstant: timeout_ms,
                };
                if SetCommTimeouts(sp.handle, &timeouts) == 0 {
                    let err = GetLastError();
                    return Err(FcError::Io(format!(
                        "SetCommTimeouts 失败 (WinError {err})"
                    )));
                }
            }
            sp.purge();
            Ok(sp)
        }
    }

    impl Drop for Win32SerialPort {
        fn drop(&mut self) {
            if !self.handle.is_null() && self.handle != INVALID_HANDLE_VALUE {
                // SAFETY: handle owned exclusively by this struct.
                unsafe {
                    CloseHandle(self.handle);
                }
                self.handle = ptr::null_mut();
            }
        }
    }

    impl SerialPort for Win32SerialPort {
        fn purge(&mut self) {
            if !self.handle.is_null() && self.handle != INVALID_HANDLE_VALUE {
                // SAFETY: valid COM handle.
                unsafe {
                    PurgeComm(
                        self.handle,
                        PURGE_RXABORT | PURGE_RXCLEAR | PURGE_TXABORT | PURGE_TXCLEAR,
                    );
                }
            }
        }

        fn write(&mut self, data: &[u8]) -> Result<usize> {
            if data.is_empty() {
                return Ok(0);
            }
            let mut written: u32 = 0;
            // SAFETY: valid COM handle and readable slice of `data.len()` bytes.
            let ok = unsafe {
                WriteFile(
                    self.handle,
                    data.as_ptr(),
                    data.len() as u32,
                    &mut written,
                    ptr::null_mut(),
                )
            };
            if ok == 0 {
                // SAFETY: GetLastError has no preconditions.
                let err = unsafe { GetLastError() };
                return Err(FcError::Io(format!("WriteFile 失败 (WinError {err})")));
            }
            Ok(written as usize)
        }

        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            if buf.is_empty() {
                return Ok(0);
            }
            let mut got: u32 = 0;
            // SAFETY: valid COM handle and writable buffer of `buf.len()` bytes.
            let ok = unsafe {
                ReadFile(
                    self.handle,
                    buf.as_mut_ptr(),
                    buf.len() as u32,
                    &mut got,
                    ptr::null_mut(),
                )
            };
            if ok == 0 {
                // SAFETY: GetLastError has no preconditions.
                let err = unsafe { GetLastError() };
                return Err(FcError::Io(format!("ReadFile 失败 (WinError {err})")));
            }
            Ok(got as usize)
        }
    }

    pub struct Win32SerialBackend;

    impl SerialBackend for Win32SerialBackend {
        fn list_usb_ports(&self) -> Vec<UsbSerialPortInfo> {
            let mut active_ports = HashSet::new();
            let Some(sc_key) = reg_open(HKEY_LOCAL_MACHINE, r"HARDWARE\DEVICEMAP\SERIALCOMM")
            else {
                return Vec::new();
            };
            let mut idx: u32 = 0;
            let mut vname = vec![0u16; 260];
            let mut vdata = vec![0u16; 260];
            loop {
                let mut vn_len = vname.len() as u32;
                let mut vd_bytes = (vdata.len() * 2) as u32;
                let mut vtype: u32 = 0;
                // SAFETY: enumerating values on open registry key into sized buffers.
                let rc = unsafe {
                    RegEnumValueW(
                        sc_key.0,
                        idx,
                        vname.as_mut_ptr(),
                        &mut vn_len,
                        ptr::null_mut(),
                        &mut vtype,
                        vdata.as_mut_ptr() as *mut u8,
                        &mut vd_bytes,
                    )
                };
                if rc == ERROR_NO_MORE_ITEMS {
                    break;
                }
                if rc == 0 && (vtype == REG_SZ || vtype == REG_EXPAND_SZ) {
                    let s = wide_to_string(&vdata).trim().to_ascii_uppercase();
                    if s.starts_with("COM") {
                        active_ports.insert(s);
                    }
                }
                idx += 1;
            }
            if active_ports.is_empty() {
                return Vec::new();
            }

            let mut found: HashMap<String, UsbSerialPortInfo> = HashMap::new();
            let Some(usb_root) = reg_open(HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Enum\USB")
            else {
                return Vec::new();
            };

            for vid_pid in reg_enum_subkeys(usb_root.0) {
                let vid_pid_up = vid_pid.to_ascii_uppercase();
                let Some(dev_key) = reg_open(usb_root.0, &vid_pid) else {
                    continue;
                };
                for inst in reg_enum_subkeys(dev_key.0) {
                    let Some(inst_key) = reg_open(dev_key.0, &inst) else {
                        continue;
                    };
                    let mut desc = String::new();
                    for field in ["FriendlyName", "DeviceDesc"] {
                        if let Some(v) = reg_query_string(inst_key.0, field) {
                            let cleaned = v.rsplit(';').next().unwrap_or(&v).trim().to_string();
                            if !cleaned.is_empty() {
                                desc = cleaned;
                                break;
                            }
                        }
                    }
                    let Some(dp_key) = reg_open(inst_key.0, "Device Parameters") else {
                        continue;
                    };
                    let Some(pname) = reg_query_string(dp_key.0, "PortName") else {
                        continue;
                    };
                    let pname_up = pname.trim().to_ascii_uppercase();
                    if !active_ports.contains(&pname_up) {
                        continue;
                    }
                    let low_desc = desc.to_ascii_lowercase();
                    if SKIP_USB_HINTS.iter().any(|h| low_desc.contains(h)) {
                        continue;
                    }
                    let mut score = 1i32;
                    for (rank, pref) in BF_USB_PRIORITY_IDS.iter().enumerate() {
                        if vid_pid_up.contains(pref) {
                            score = 100 - rank as i32;
                            break;
                        }
                    }
                    if low_desc.contains("betaflight")
                        || low_desc.contains("stm")
                        || low_desc.contains("at32")
                    {
                        score += 10;
                    }
                    let replace = found
                        .get(&pname_up)
                        .map(|prev| score > prev.priority)
                        .unwrap_or(true);
                    if replace {
                        found.insert(
                            pname_up.clone(),
                            UsbSerialPortInfo {
                                port: pname_up,
                                vid_pid: vid_pid_up.clone(),
                                desc: if desc.is_empty() {
                                    vid_pid_up.clone()
                                } else {
                                    desc
                                },
                                priority: score,
                            },
                        );
                    }
                }
            }

            let mut list: Vec<UsbSerialPortInfo> = found.into_values().collect();
            list.sort_by(|a, b| {
                b.priority
                    .cmp(&a.priority)
                    .then_with(|| a.port.cmp(&b.port))
            });
            list
        }

        fn open_port(
            &self,
            port: &str,
            baudrate: u32,
            timeout_ms: u32,
        ) -> Result<Box<dyn SerialPort>> {
            Ok(Box::new(Win32SerialPort::open(port, baudrate, timeout_ms)?))
        }
    }
}
