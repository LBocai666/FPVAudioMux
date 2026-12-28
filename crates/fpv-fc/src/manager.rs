//! Thread-safe Betaflight Blackbox workflow state machine (`FcBlackboxManager`):
//! detection, MSC transition, safe dual-SHA256 export, safe eject, and fault-tolerant flash erase.

use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use chrono::Local;
use serde::{Deserialize, Serialize};

use crate::error::{FcError, Result};
use crate::msc::{
    EjectResult, ExportResult, MscBackend, MscDriveInfo, detect_msc_drive, eject_msc_drive,
    export_bbl_files,
};
use crate::msp::{MspCommand, parse_dataflash_summary};
use crate::serial::{
    BusyPortInfo, FcInfo, SerialBackend, detect_fc, msp_request, probe_fc_on_port,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LastExportSummary {
    pub time_str: String,
    pub dest_dir: String,
    pub copied_count: usize,
    pub renamed_count: usize,
    pub skipped_count: usize,
    pub verified_count: usize,
    pub files: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EraseStatus {
    Idle,
    Erasing,
    Done,
    Error,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EraseState {
    pub status: EraseStatus,
    pub port: String,
    pub total_bytes: u32,
    pub initial_used_bytes: u32,
    pub current_used_bytes: u32,
    pub ready: bool,
    pub elapsed_s: f64,
    pub poll_count: usize,
    pub message: String,
    pub error: Option<String>,
}

impl Default for EraseState {
    fn default() -> Self {
        Self {
            status: EraseStatus::Idle,
            port: String::new(),
            total_bytes: 0,
            initial_used_bytes: 0,
            current_used_bytes: 0,
            ready: false,
            elapsed_s: 0.0,
            poll_count: 0,
            message: String::new(),
            error: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum FcStatus {
    Idle {
        last_export: Option<LastExportSummary>,
    },
    FcConnected {
        fc: FcInfo,
        last_export: Option<LastExportSummary>,
    },
    Busy {
        busy_ports: Vec<BusyPortInfo>,
        message: String,
        last_export: Option<LastExportSummary>,
    },
    MscMounted {
        msc: MscDriveInfo,
        last_export: Option<LastExportSummary>,
    },
    Erasing {
        erase: EraseState,
        last_export: Option<LastExportSummary>,
    },
    EraseDone {
        erase: EraseState,
        last_export: Option<LastExportSummary>,
    },
    EraseError {
        erase: EraseState,
        last_export: Option<LastExportSummary>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnterMscResult {
    pub ok: bool,
    pub port: String,
    pub message: String,
}

#[derive(Debug, Clone, Copy)]
pub struct ManagerTimings {
    pub erase_initial_delay: Duration,
    pub erase_poll_interval: Duration,
    pub erase_false_ready_timeout: Duration,
    pub erase_max_duration: Duration,
    pub eject_retry_count: usize,
    pub eject_retry_delay: Duration,
}

impl Default for ManagerTimings {
    fn default() -> Self {
        Self {
            erase_initial_delay: Duration::from_millis(500),
            erase_poll_interval: Duration::from_millis(500),
            erase_false_ready_timeout: Duration::from_secs(5),
            erase_max_duration: Duration::from_secs(90),
            eject_retry_count: 3,
            eject_retry_delay: Duration::from_millis(300),
        }
    }
}

struct SharedState {
    erase: EraseState,
    last_export: Option<LastExportSummary>,
}

fn norm_drive_key(p: &str) -> String {
    let pb = Path::new(p);
    let abs = fs::canonicalize(pb).unwrap_or_else(|_| pb.to_path_buf());
    let mut s = abs
        .to_string_lossy()
        .trim_start_matches(r"\\?\")
        .to_ascii_lowercase();
    while s.len() > 3 && (s.ends_with('\\') || s.ends_with('/')) {
        s.pop();
    }
    s
}

/// Thread-safe coordinator for Betaflight FC Blackbox workflow.
#[derive(Clone)]
pub struct FcBlackboxManager {
    serial: Arc<dyn SerialBackend>,
    msc: Arc<dyn MscBackend>,
    timings: ManagerTimings,
    state: Arc<Mutex<SharedState>>,
    /// Serializes direct COM-port / MSC-volume hardware operations so background status
    /// polling never contends with `enter_msc`, `export_selected`, `eject_msc`, or `start_erase_flash`.
    io_lock: Arc<Mutex<()>>,
}

impl FcBlackboxManager {
    /// Construct a manager with injected backends (100% Mock-safe for tests).
    pub fn with_backends(
        serial: Arc<dyn SerialBackend>,
        msc: Arc<dyn MscBackend>,
        timings: ManagerTimings,
    ) -> Self {
        Self {
            serial,
            msc,
            timings,
            state: Arc::new(Mutex::new(SharedState {
                erase: EraseState::default(),
                last_export: None,
            })),
            io_lock: Arc::new(Mutex::new(())),
        }
    }

    /// Construct the native Windows manager (only used when the user explicitly clicks FC actions in GUI).
    #[cfg(windows)]
    pub fn new_windows() -> Self {
        Self::with_backends(
            Arc::new(crate::serial::win32::Win32SerialBackend),
            Arc::new(crate::msc::win32::Win32MscBackend),
            ManagerTimings::default(),
        )
    }

    /// Poll current FC/MSC/Erase state. Passing `ack_erase = true` clears completed/failed erase state back to normal detection.
    pub fn get_status(&self, ack_erase: bool) -> FcStatus {
        let (es, last_exp) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if ack_erase && matches!(st.erase.status, EraseStatus::Done | EraseStatus::Error) {
                st.erase = EraseState::default();
            }
            (st.erase.clone(), st.last_export.clone())
        };

        match es.status {
            EraseStatus::Erasing => {
                return FcStatus::Erasing {
                    erase: es,
                    last_export: last_exp,
                };
            }
            EraseStatus::Done => {
                return FcStatus::EraseDone {
                    erase: es,
                    last_export: last_exp,
                };
            }
            EraseStatus::Error => {
                return FcStatus::EraseError {
                    erase: es,
                    last_export: last_exp,
                };
            }
            EraseStatus::Idle => {}
        }

        // Serialize hardware probes with active FC/MSC operations to prevent Win32 COM
        // `ERROR_ACCESS_DENIED` or `FSCTL_LOCK_VOLUME` handle contention.
        let _io = self.io_lock.lock().unwrap_or_else(|e| e.into_inner());
        // Re-check erase status in case `start_erase_flash` transitioned while waiting for `io_lock`.
        {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            match st.erase.status {
                EraseStatus::Erasing => {
                    return FcStatus::Erasing {
                        erase: st.erase.clone(),
                        last_export: st.last_export.clone(),
                    };
                }
                EraseStatus::Done => {
                    return FcStatus::EraseDone {
                        erase: st.erase.clone(),
                        last_export: st.last_export.clone(),
                    };
                }
                EraseStatus::Error => {
                    return FcStatus::EraseError {
                        erase: st.erase.clone(),
                        last_export: st.last_export.clone(),
                    };
                }
                EraseStatus::Idle => {}
            }
        }

        if let Some(msc) = detect_msc_drive(self.msc.as_ref()) {
            return FcStatus::MscMounted {
                msc,
                last_export: last_exp,
            };
        }

        let fc_res = detect_fc(self.serial.as_ref());
        if let Some(fc) = fc_res.fc {
            return FcStatus::FcConnected {
                fc,
                last_export: last_exp,
            };
        }
        if !fc_res.busy_ports.is_empty() {
            let msg = fc_res.busy_ports[0].reason.clone();
            return FcStatus::Busy {
                busy_ports: fc_res.busy_ports,
                message: msg,
                last_export: last_exp,
            };
        }

        FcStatus::Idle {
            last_export: last_exp,
        }
    }

    /// Verify `BTFL` identity + disarmed + flash supported, then send `MSP_REBOOT(MSC)`.
    pub fn enter_msc(&self, expected_port: Option<&str>) -> Result<EnterMscResult> {
        let _io = self.io_lock.lock().unwrap_or_else(|e| e.into_inner());
        {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.erase.status == EraseStatus::Erasing {
                return Err(FcError::BusyConflict(
                    "正在擦除黑匣子闪存，禁止切换 U 盘模式".into(),
                ));
            }
        }

        let port_trimmed = expected_port.map(str::trim).filter(|s| !s.is_empty());
        let (port, fc) = if let Some(p) = port_trimmed {
            let Some(fc) = probe_fc_on_port(self.serial.as_ref(), p)? else {
                return Err(FcError::SafetyBlocked(format!(
                    "串口 {p} 不是 Betaflight 飞控或未响应"
                )));
            };
            (p.to_string(), fc)
        } else {
            let det = detect_fc(self.serial.as_ref());
            if let Some(fc) = det.fc {
                let p = fc.port.clone();
                (p, fc)
            } else if !det.busy_ports.is_empty() {
                return Err(FcError::SerialBusy(det.busy_ports[0].reason.clone()));
            } else {
                return Err(FcError::Io("未检测到已连接的 Betaflight 飞控串口".into()));
            }
        };

        if fc.armed {
            return Err(FcError::SafetyBlocked(
                "检测到飞控处于解锁状态，禁止进入 U 盘模式".into(),
            ));
        }
        if !fc.flash.supported {
            return Err(FcError::SafetyBlocked(
                "当前飞控未启用板载黑匣子闪存（无法使用 U 盘模式）".into(),
            ));
        }

        let mut ser = self.serial.open_port(&port, 115_200, 220)?;
        match msp_request(
            ser.as_mut(),
            MspCommand::RebootMsc,
            Duration::from_millis(300),
            true,
        ) {
            Ok(_) => {}
            Err(FcError::Msp(msg)) if msg.contains("拒绝") => return Err(FcError::Msp(msg)),
            Err(FcError::Msp(_)) | Err(FcError::Io(_)) => {
                // USB CDC commonly disconnects immediately upon reboot into MSC
            }
            Err(e) => return Err(e),
        }

        Ok(EnterMscResult {
            ok: true,
            port: port.clone(),
            message: format!("已向飞控 ({port}) 发送 U 盘模式指令，正在等待 Windows 识别盘符..."),
        })
    }

    /// Safely export checked `.bbl` files from the confirmed MSC drive to `dest_dir`.
    pub fn export_selected(
        &self,
        drive: &str,
        filenames: &[String],
        dest_dir: &Path,
    ) -> Result<ExportResult> {
        if drive.trim().is_empty() {
            return Err(FcError::InvalidInput("缺少飞控 U 盘路径".into()));
        }
        let _io = self.io_lock.lock().unwrap_or_else(|e| e.into_inner());
        let Some(msc) = detect_msc_drive(self.msc.as_ref()) else {
            return Err(FcError::Io(
                "未检测到已挂载的飞控 U 盘，请先进入 U 盘模式".into(),
            ));
        };
        if norm_drive_key(&msc.drive) != norm_drive_key(drive) {
            return Err(FcError::InvalidInput(format!(
                "指定盘符 {drive} 不是当前已识别的飞控 U 盘 ({})",
                msc.drive
            )));
        }

        let res = export_bbl_files(Path::new(&msc.drive), filenames, dest_dir, Some(&msc))?;
        let summary = LastExportSummary {
            time_str: Local::now().format("%H:%M:%S").to_string(),
            dest_dir: res.dest_dir.clone(),
            copied_count: res.copied_count,
            renamed_count: res.renamed_count,
            skipped_count: res.skipped_count,
            verified_count: res.verified_count,
            files: res.files.iter().map(|f| f.dest_name.clone()).collect(),
        };
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.last_export = Some(summary);
        }
        Ok(res)
    }

    /// Safely lock (3x retry), dismount, and eject the confirmed Betaflight MSC drive.
    pub fn eject_msc(&self, drive: &str) -> Result<EjectResult> {
        if drive.trim().is_empty() {
            return Err(FcError::InvalidInput("缺少飞控 U 盘路径".into()));
        }
        let _io = self.io_lock.lock().unwrap_or_else(|e| e.into_inner());
        let Some(msc) = detect_msc_drive(self.msc.as_ref()) else {
            return Err(FcError::Io("未检测到已挂载的飞控 U 盘".into()));
        };
        if norm_drive_key(&msc.drive) != norm_drive_key(drive) {
            return Err(FcError::InvalidInput(format!(
                "指定盘符 {drive} 不是当前已识别的飞控 U 盘 ({})",
                msc.drive
            )));
        }
        eject_msc_drive(
            self.msc.as_ref(),
            &msc.drive,
            self.timings.eject_retry_count,
            self.timings.eject_retry_delay,
        )
    }

    /// Start background flash erase after enforcing `confirm == true`, `BTFL` identity,
    /// disarmed state, flash supported/ready, and non-empty used bytes.
    pub fn start_erase_flash(&self, confirm: bool, expected_port: &str) -> Result<EraseState> {
        if !confirm {
            return Err(FcError::InvalidInput(
                "必须明确勾选二次确认 (confirm=true) 后才能擦除黑匣子闪存".into(),
            ));
        }
        let port = expected_port.trim();
        if port.is_empty() {
            return Err(FcError::InvalidInput(
                "缺少目标飞控串口号 expected_port".into(),
            ));
        }

        // Hold `io_lock` across the entire check -> probe -> MSP_DATAFLASH_ERASE -> state transition
        // sequence so two concurrent calls can NEVER both transmit `MSP_DATAFLASH_ERASE`, and
        // `get_status()` can NEVER touch the COM port mid-transition.
        let _io = self.io_lock.lock().unwrap_or_else(|e| e.into_inner());
        {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.erase.status == EraseStatus::Erasing {
                return Err(FcError::BusyConflict(
                    "当前正在擦除黑匣子闪存，请等待完成".into(),
                ));
            }
        }

        let Some(fc) = probe_fc_on_port(self.serial.as_ref(), port)? else {
            return Err(FcError::SafetyBlocked(format!(
                "无法在串口 {port} 确认 Betaflight 飞控身份，已拒绝擦除"
            )));
        };
        if fc.armed {
            return Err(FcError::SafetyBlocked(
                "安全拦截：飞控当前处于解锁状态，禁止擦除黑匣子闪存".into(),
            ));
        }
        if !fc.flash.supported {
            return Err(FcError::SafetyBlocked(
                "当前飞控未启用板载黑匣子闪存".into(),
            ));
        }
        if !fc.flash.ready {
            return Err(FcError::SafetyBlocked("飞控闪存正忙，请稍候重试".into()));
        }
        if fc.flash.used_bytes == 0 {
            return Err(FcError::SafetyBlocked(
                "黑匣子闪存已是空盘 (0 B)，无需重复擦除".into(),
            ));
        }

        {
            let mut ser = self.serial.open_port(port, 115_200, 300)?;
            match msp_request(
                ser.as_mut(),
                MspCommand::DataflashErase,
                Duration::from_millis(350),
                true,
            ) {
                Ok(_) => {}
                Err(FcError::Msp(msg)) if msg.contains("拒绝") => return Err(FcError::Msp(msg)),
                Err(FcError::Msp(_)) | Err(FcError::Io(_)) => {
                    // Targets such as PY25Q128HA may begin chip erase immediately before replying
                }
                Err(e) => return Err(e),
            }
        }

        let initial_state = EraseState {
            status: EraseStatus::Erasing,
            port: port.to_string(),
            total_bytes: fc.flash.total_bytes,
            initial_used_bytes: fc.flash.used_bytes,
            current_used_bytes: fc.flash.used_bytes,
            ready: false,
            elapsed_s: 0.0,
            poll_count: 0,
            message: "已发送擦除指令，正在清空黑匣子闪存（请勿拔掉 USB）...".into(),
            error: None,
        };
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.erase.status == EraseStatus::Erasing {
                return Err(FcError::BusyConflict(
                    "当前正在擦除黑匣子闪存，请等待完成".into(),
                ));
            }
            st.erase = initial_state.clone();
        }

        let mgr = self.clone();
        let port_owned = port.to_string();
        let start_mono = Instant::now();
        thread::spawn(move || {
            mgr.erase_poll_worker(&port_owned, start_mono);
        });

        Ok(initial_state)
    }

    fn erase_poll_worker(&self, port: &str, start_mono: Instant) {
        if !self.timings.erase_initial_delay.is_zero() {
            thread::sleep(self.timings.erase_initial_delay);
        }

        let mut false_ready_since: Option<Instant> = None;
        let mut busy_err: usize = 0;
        let mut last_transient_err = String::new();
        let mut poll_count: usize = 0;

        loop {
            let elapsed = start_mono.elapsed();
            let elapsed_r = (elapsed.as_secs_f64() * 10.0).round() / 10.0;
            if elapsed > self.timings.erase_max_duration {
                let err_tail = if last_transient_err.is_empty() {
                    String::new()
                } else {
                    format!("（最后串口状态: {last_transient_err}）")
                };
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                st.erase.status = EraseStatus::Error;
                st.erase.elapsed_s = elapsed_r;
                st.erase.message = "擦除超时".into();
                st.erase.error = Some(format!(
                    "擦除超时（超过 {} 秒未归零）{err_tail}，请重新连接飞控核对闪存状态",
                    self.timings.erase_max_duration.as_secs()
                ));
                return;
            }

            poll_count += 1;
            let summary_res = self
                .serial
                .open_port(port, 115_200, 300)
                .and_then(|mut ser| {
                    let raw = msp_request(
                        ser.as_mut(),
                        MspCommand::DataflashSummary,
                        Duration::from_millis(450),
                        true,
                    )?;
                    parse_dataflash_summary(&raw)
                });

            let summary = match summary_res {
                Ok(s) => {
                    busy_err = 0;
                    last_transient_err.clear();
                    s
                }
                Err(FcError::SerialBusy(reason)) => {
                    busy_err += 1;
                    if busy_err >= 6 {
                        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                        st.erase.status = EraseStatus::Error;
                        st.erase.elapsed_s = elapsed_r;
                        st.erase.poll_count = poll_count;
                        st.erase.message = "串口被占用".into();
                        st.erase.error = Some(format!("擦除轮询期间串口被其他程序占用: {reason}"));
                        return;
                    }
                    {
                        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                        st.erase.elapsed_s = elapsed_r;
                        st.erase.poll_count = poll_count;
                        st.erase.message =
                            format!("串口正忙，正在等待重新探测 ({elapsed_r:.1}s)...");
                    }
                    if !self.timings.erase_poll_interval.is_zero() {
                        thread::sleep(self.timings.erase_poll_interval);
                    }
                    continue;
                }
                Err(FcError::Io(e)) | Err(FcError::Msp(e)) => {
                    // PY25Q128HA 16MB SPI Flash chip erase often causes transient WinError 121
                    // write timeouts / brief USB silence for 10-30s. Keep polling until max_duration.
                    false_ready_since = None;
                    busy_err = 0;
                    last_transient_err = e;
                    {
                        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                        st.erase.elapsed_s = elapsed_r;
                        st.erase.poll_count = poll_count;
                        st.erase.message = format!(
                            "闪存芯片全片擦除中（擦除期间串口暂时无响应属正常现象，已耗时 {elapsed_r:.1}s，请勿拔掉 USB）..."
                        );
                    }
                    if !self.timings.erase_poll_interval.is_zero() {
                        thread::sleep(self.timings.erase_poll_interval);
                    }
                    continue;
                }
                Err(other) => {
                    let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    st.erase.status = EraseStatus::Error;
                    st.erase.elapsed_s = elapsed_r;
                    st.erase.poll_count = poll_count;
                    st.erase.message = "擦除异常".into();
                    st.erase.error = Some(other.to_string());
                    return;
                }
            };

            if summary.ready && summary.used_bytes == 0 {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                st.erase.status = EraseStatus::Done;
                st.erase.ready = true;
                st.erase.current_used_bytes = 0;
                st.erase.total_bytes = summary.total_bytes;
                st.erase.elapsed_s = elapsed_r;
                st.erase.poll_count = poll_count;
                st.erase.error = None;
                st.erase.message = "黑匣子闪存已完全清空 (0 B)，现在可以安全拔掉 USB".into();
                return;
            }

            if summary.ready && summary.used_bytes > 0 {
                let since = *false_ready_since.get_or_insert_with(Instant::now);
                if since.elapsed() >= self.timings.erase_false_ready_timeout {
                    let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    st.erase.status = EraseStatus::Error;
                    st.erase.ready = true;
                    st.erase.current_used_bytes = summary.used_bytes;
                    st.erase.elapsed_s = elapsed_r;
                    st.erase.poll_count = poll_count;
                    st.erase.message = "擦除未生效".into();
                    st.erase.error = Some(
                        "闪存持续显示就绪但已用容量未归零，擦除未生效，请检查飞控供电/解锁状态后重试"
                            .into(),
                    );
                    return;
                }
            } else {
                false_ready_since = None;
            }

            {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                st.erase.status = EraseStatus::Erasing;
                st.erase.ready = summary.ready;
                st.erase.current_used_bytes = summary.used_bytes;
                st.erase.total_bytes = summary.total_bytes;
                st.erase.elapsed_s = elapsed_r;
                st.erase.poll_count = poll_count;
                st.erase.message = format!("正在擦除板载闪存... 已耗时 {elapsed_r:.1}s");
            }

            if !self.timings.erase_poll_interval.is_zero() {
                thread::sleep(self.timings.erase_poll_interval);
            }
        }
    }
}
