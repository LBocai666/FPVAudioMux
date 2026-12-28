//! `fpv-fc`: Betaflight Blackbox MSP v1 + MSC USB exporter and flash eraser.
//!
//! Safety guarantees:
//! - Compile-time sealed [`msp::MspCommand`] whitelist (read-only queries, `RebootMsc`, `DataflashErase` only).
//! - All tests in this crate run 100% against Mock backends — NEVER probing or touching real COM ports or drives.

pub mod error;
pub mod manager;
pub mod msc;
pub mod msp;
pub mod serial;

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use crate::error::{FcError, Result};
    use crate::manager::{EraseStatus, FcBlackboxManager, FcStatus, ManagerTimings};
    use crate::msc::{
        ExportAction, MscBackend, RemovableDriveInfo, export_bbl_files,
        run_lock_dismount_eject_sequence, scan_msc_drive, sha256_file_hex,
    };
    use crate::msp::{
        MspCommand, is_armed_from_status, pack_msp_v1, parse_board_info, parse_dataflash_summary,
        parse_msp_v1, xor_checksum,
    };
    use crate::serial::{
        DTR_CONTROL_ENABLE, RTS_CONTROL_ENABLE, SerialBackend, SerialPort, UsbSerialPortInfo,
        build_dcb_bitfields, detect_fc, probe_fc_on_port,
    };

    fn make_reply(cmd: u8, payload: &[u8], err: bool) -> Vec<u8> {
        let hdr = if err { b"$M!" } else { b"$M>" };
        let len = payload.len() as u8;
        let chk = xor_checksum(len, cmd, payload);
        let mut out = Vec::with_capacity(6 + payload.len());
        out.extend_from_slice(hdr);
        out.push(len);
        out.push(cmd);
        out.extend_from_slice(payload);
        out.push(chk);
        out
    }

    fn make_status_payload(flags: u32) -> Vec<u8> {
        let mut v = vec![0u8; 11];
        v[0..2].copy_from_slice(&250u16.to_le_bytes());
        v[6..10].copy_from_slice(&flags.to_le_bytes());
        v
    }

    fn make_flash_payload(ready: bool, supported: bool, total: u32, used: u32) -> Vec<u8> {
        let mut flags = 0u8;
        if ready {
            flags |= 0x01;
        }
        if supported {
            flags |= 0x02;
        }
        let mut v = Vec::with_capacity(13);
        v.push(flags);
        v.extend_from_slice(&256u32.to_le_bytes());
        v.extend_from_slice(&total.to_le_bytes());
        v.extend_from_slice(&used.to_le_bytes());
        v
    }

    fn make_fake_bbl(path: &Path, size: usize, dt_iso: Option<&str>, tag: &[u8]) {
        let mut data =
            b"H Product:Blackbox flight data recorder by Nicholas Sherlock\nH Data version:2\n"
                .to_vec();
        if let Some(dt) = dt_iso {
            data.extend_from_slice(format!("H Log start datetime:{dt}\n").as_bytes());
        }
        data.extend_from_slice(tag);
        if data.len() < size {
            data.resize(size, b'A');
        }
        fs::write(path, &data).unwrap();
    }

    fn fresh_temp_dir(name: &str) -> PathBuf {
        static CNT: AtomicUsize = AtomicUsize::new(1);
        let p = std::env::temp_dir().join(format!(
            "fpv_fc_test_{}_{}_{}",
            name,
            std::process::id(),
            CNT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    // ---- Mock Serial & MSC Backends (100% Hardware-Free) ----

    #[derive(Clone)]
    struct MockFcState {
        variant: String,
        armed: bool,
        box_ids: Vec<u8>,
        flash_supported: bool,
        flash_ready: bool,
        flash_total: u32,
        flash_used: u32,
        /// Optional scripted responses for DataflashSummary polls during erase:
        /// `Ok((ready, used))` or `Err(FcError)` (e.g. WinError 121 transient write failure).
        erase_script: VecDeque<Result<(bool, u32)>>,
        busy_port: bool,
        sent_cmds: Vec<(u8, Vec<u8>)>,
    }

    impl Default for MockFcState {
        fn default() -> Self {
            Self {
                variant: "BTFL".into(),
                armed: false,
                box_ids: vec![0, 1, 2, 26], // BOXARM at bit 0 by default
                flash_supported: true,
                flash_ready: true,
                flash_total: 16 * 1024 * 1024,
                flash_used: 2 * 1024 * 1024,
                erase_script: VecDeque::new(),
                busy_port: false,
                sent_cmds: Vec::new(),
            }
        }
    }

    struct MockSerialPort {
        state: Arc<Mutex<MockFcState>>,
        rx_buf: VecDeque<u8>,
    }

    impl SerialPort for MockSerialPort {
        fn purge(&mut self) {
            self.rx_buf.clear();
        }

        fn write(&mut self, data: &[u8]) -> Result<usize> {
            if data.len() < 6 || &data[0..3] != b"$M<" {
                return Err(FcError::Msp("invalid request frame".into()));
            }
            let len = data[3] as usize;
            let cmd = data[4];
            let payload = data[5..5 + len].to_vec();

            let mut st = self.state.lock().unwrap();
            st.sent_cmds.push((cmd, payload));

            let reply = match cmd {
                2 => make_reply(2, st.variant.as_bytes(), false),
                1 => make_reply(1, &[0, 1, 47], false),
                3 => make_reply(3, &[4, 5, 2], false),
                4 => {
                    let mut b = b"BFP4".to_vec();
                    b.extend_from_slice(&[0, 0, 0, 0]);
                    let t = b"BETAFPVG473";
                    b.push(t.len() as u8);
                    b.extend_from_slice(t);
                    let n = b"BETAFPVG473_V3";
                    b.push(n.len() as u8);
                    b.extend_from_slice(n);
                    make_reply(4, &b, false)
                }
                10 => make_reply(10, b"PAVO20_PRO_II", false),
                119 => make_reply(119, &st.box_ids, false),
                101 => {
                    let arm_bit = st.box_ids.iter().position(|&id| id == 0).unwrap_or(0);
                    let flags = if st.armed { 1u32 << arm_bit } else { 0 };
                    make_reply(101, &make_status_payload(flags), false)
                }
                70 => {
                    if let Some(step) = st.erase_script.pop_front() {
                        match step {
                            Ok((rdy, used)) => make_reply(
                                70,
                                &make_flash_payload(rdy, st.flash_supported, st.flash_total, used),
                                false,
                            ),
                            Err(e) => return Err(e),
                        }
                    } else {
                        make_reply(
                            70,
                            &make_flash_payload(
                                st.flash_ready,
                                st.flash_supported,
                                st.flash_total,
                                st.flash_used,
                            ),
                            false,
                        )
                    }
                }
                68 => make_reply(68, &[], false),
                72 => make_reply(72, &[], false),
                other => make_reply(other, &[], true),
            };
            self.rx_buf.extend(reply);
            Ok(data.len())
        }

        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            let mut n = 0;
            while n < buf.len() {
                if let Some(b) = self.rx_buf.pop_front() {
                    buf[n] = b;
                    n += 1;
                } else {
                    break;
                }
            }
            Ok(n)
        }
    }

    struct MockSerialBackend {
        ports: Vec<UsbSerialPortInfo>,
        fc_state: Arc<Mutex<MockFcState>>,
    }

    impl SerialBackend for MockSerialBackend {
        fn list_usb_ports(&self) -> Vec<UsbSerialPortInfo> {
            self.ports.clone()
        }

        fn open_port(
            &self,
            port: &str,
            _baudrate: u32,
            _timeout_ms: u32,
        ) -> Result<Box<dyn SerialPort>> {
            if !self.ports.iter().any(|p| p.port == port) {
                return Err(FcError::Io(format!("无法打开串口 {port} (WinError 2)")));
            }
            let st = self.fc_state.lock().unwrap();
            if st.busy_port {
                return Err(FcError::SerialBusy(format!(
                    "串口 {port} 已被占用（请先关闭 Betaflight 地面站）"
                )));
            }
            drop(st);
            Ok(Box::new(MockSerialPort {
                state: Arc::clone(&self.fc_state),
                rx_buf: VecDeque::new(),
            }))
        }
    }

    struct MockMscBackend {
        drives: Arc<Mutex<Vec<RemovableDriveInfo>>>,
        eject_calls: Arc<AtomicUsize>,
        fail_eject: Arc<Mutex<Option<String>>>,
    }

    impl MockMscBackend {
        fn empty() -> Self {
            Self {
                drives: Arc::new(Mutex::new(Vec::new())),
                eject_calls: Arc::new(AtomicUsize::new(0)),
                fail_eject: Arc::new(Mutex::new(None)),
            }
        }
    }

    impl MscBackend for MockMscBackend {
        fn list_removable_drives(&self) -> Vec<RemovableDriveInfo> {
            self.drives.lock().unwrap().clone()
        }

        fn eject_volume(
            &self,
            _drive_letter: &str,
            _retry_count: usize,
            _retry_delay: Duration,
        ) -> Result<()> {
            self.eject_calls.fetch_add(1, Ordering::Relaxed);
            if let Some(ref msg) = *self.fail_eject.lock().unwrap() {
                return Err(FcError::Io(msg.clone()));
            }
            Ok(())
        }
    }

    fn fast_timings() -> ManagerTimings {
        ManagerTimings {
            erase_initial_delay: Duration::from_millis(20),
            erase_poll_interval: Duration::from_millis(15),
            erase_false_ready_timeout: Duration::from_millis(90),
            erase_max_duration: Duration::from_millis(600),
            eject_retry_count: 3,
            eject_retry_delay: Duration::from_millis(1),
        }
    }

    // ---- Tests ----

    #[test]
    fn compile_time_msp_whitelist_and_framing_checksums() {
        // Every allowed command packs cleanly and contains ONLY whitelisted codes
        let allowed_codes = [1u8, 2, 3, 4, 10, 68, 70, 72, 101, 119];
        assert_eq!(MspCommand::ALL.len(), allowed_codes.len());
        for cmd in MspCommand::ALL {
            assert!(allowed_codes.contains(&cmd.code()));
            let frame = pack_msp_v1(cmd);
            assert_eq!(&frame[..3], b"$M<");
            let len = frame[3] as usize;
            assert_eq!(frame[4], cmd.code());
            assert_eq!(frame.len(), 6 + len);
            assert_eq!(
                frame[5 + len],
                xor_checksum(len as u8, cmd.code(), &frame[5..5 + len])
            );
        }
        // Hardcoded RebootMsc payload is strictly [2]
        let reb = pack_msp_v1(MspCommand::RebootMsc);
        assert_eq!(reb[3], 1);
        assert_eq!(reb[4], 68);
        assert_eq!(reb[5], 2);

        // Hardcoded DataflashErase payload is strictly empty []
        let era = pack_msp_v1(MspCommand::DataflashErase);
        assert_eq!(era[3], 0);
        assert_eq!(era[4], 72);

        // Parse OK, noise prefix, bad checksum, $M! error
        let mut noisy = b"junk".to_vec();
        noisy.extend_from_slice(&make_reply(2, b"BTFL", false));
        let (rcmd, pay) = parse_msp_v1(&noisy, Some(2)).unwrap();
        assert_eq!(rcmd, 2);
        assert_eq!(pay, b"BTFL");

        let mut bad = make_reply(2, b"BTFL", false);
        *bad.last_mut().unwrap() ^= 0xFF;
        assert!(parse_msp_v1(&bad, Some(2)).is_err());

        let err_frame = make_reply(72, &[], true);
        let err = parse_msp_v1(&err_frame, Some(72)).unwrap_err();
        assert!(err.to_string().contains("拒绝"));

        // Decoders
        let flash = parse_dataflash_summary(&make_flash_payload(true, true, 16_777_216, 4_194_304))
            .unwrap();
        assert!(flash.ready && flash.supported);
        assert_eq!(flash.used_pct, 25.0);

        let mut bi = b"BFP4".to_vec();
        bi.extend_from_slice(&[0, 0, 0, 0, 5]);
        bi.extend_from_slice(b"G473T");
        bi.push(7);
        bi.extend_from_slice(b"G473_V3");
        let board = parse_board_info(&bi);
        assert_eq!(board.board_id, "BFP4");
        assert_eq!(board.target_name, "G473T");
        assert_eq!(board.board_name, "G473_V3");
    }

    #[cfg(windows)]
    #[test]
    fn win32_dcb_and_commtimeouts_abi_layout() {
        use std::mem::{offset_of, size_of};
        use windows_sys::Win32::Devices::Communication::{COMMTIMEOUTS, DCB};
        assert_eq!(size_of::<DCB>(), 28);
        assert_eq!(size_of::<COMMTIMEOUTS>(), 20);
        assert_eq!(offset_of!(DCB, _bitfield), 8);
        assert_eq!(offset_of!(DCB, ByteSize), 18);
        assert_eq!(offset_of!(DCB, StopBits), 20);
        assert_eq!(offset_of!(DCB, wReserved1), 26);
        assert_eq!(
            build_dcb_bitfields(true, DTR_CONTROL_ENABLE, RTS_CONTROL_ENABLE),
            0x1011
        );
    }

    #[test]
    fn dynamic_boxarm_at_non_zero_bit_blocks_msc_and_erase() {
        // Put BOXARM (permanent ID 0) at bit index 3, NOT bit 0!
        let box_ids = [1u8, 2, 26, 0, 13];
        assert!(!is_armed_from_status(&box_ids, &make_status_payload(1 << 0)).unwrap());
        assert!(is_armed_from_status(&box_ids, &make_status_payload(1 << 3)).unwrap());

        let fc_st = Arc::new(Mutex::new(MockFcState {
            armed: true,
            box_ids: box_ids.to_vec(),
            ..Default::default()
        }));
        let ser = Arc::new(MockSerialBackend {
            ports: vec![UsbSerialPortInfo {
                port: "COM9".into(),
                vid_pid: "VID_0483&PID_5740".into(),
                desc: "STM32 VCP".into(),
                priority: 100,
            }],
            fc_state: Arc::clone(&fc_st),
        });
        let mgr = FcBlackboxManager::with_backends(
            ser,
            Arc::new(MockMscBackend::empty()),
            fast_timings(),
        );

        let err_msc = mgr.enter_msc(Some("COM9")).unwrap_err();
        assert!(err_msc.to_string().contains("解锁"));
        let err_erase = mgr.start_erase_flash(true, "COM9").unwrap_err();
        assert!(err_erase.to_string().contains("解锁"));

        // Neither RebootMsc (68) nor DataflashErase (72) was ever transmitted!
        let sent = &fc_st.lock().unwrap().sent_cmds;
        assert!(!sent.iter().any(|(c, _)| *c == 68 || *c == 72));
    }

    #[test]
    fn non_btfl_stops_immediately_after_fc_variant_and_busy_port_reported() {
        let fc_st = Arc::new(Mutex::new(MockFcState {
            variant: "INAV".into(),
            ..Default::default()
        }));
        let ser = MockSerialBackend {
            ports: vec![UsbSerialPortInfo {
                port: "COM4".into(),
                vid_pid: "VID_0483&PID_5740".into(),
                desc: "STM32 VCP".into(),
                priority: 100,
            }],
            fc_state: Arc::clone(&fc_st),
        };
        assert!(probe_fc_on_port(&ser, "COM4").unwrap().is_none());
        let sent = fc_st.lock().unwrap().sent_cmds.clone();
        assert_eq!(sent.len(), 1);
        assert_eq!(sent[0].0, MspCommand::FcVariant.code());

        // Busy port detection
        let busy_st = Arc::new(Mutex::new(MockFcState {
            busy_port: true,
            ..Default::default()
        }));
        let ser_busy = MockSerialBackend {
            ports: vec![UsbSerialPortInfo {
                port: "COM5".into(),
                vid_pid: "VID_0483&PID_5740".into(),
                desc: "STM32 VCP".into(),
                priority: 100,
            }],
            fc_state: busy_st,
        };
        let det = detect_fc(&ser_busy);
        assert!(!det.found);
        assert_eq!(det.busy_ports.len(), 1);
        assert_eq!(det.busy_ports[0].port, "COM5");
    }

    #[test]
    fn msc_filter_dual_sha256_dedup_rename_and_security_guards() {
        let tmp = fresh_temp_dir("msc_export");
        let msc_dir = tmp.join("msc_drive");
        let dest_dir = tmp.join("dest_dir");
        fs::create_dir_all(&msc_dir).unwrap();
        fs::create_dir_all(&dest_dir).unwrap();

        // Populate fake MSC drive: virtual view, empty 6KB shell, garbage header, and 2 valid BBLs
        make_fake_bbl(&msc_dir.join("btfl_all.bbl"), 60_000, None, b"all");
        make_fake_bbl(&msc_dir.join("btfl_001.bbl"), 6_144, None, b"empty");
        fs::write(msc_dir.join("btfl_bad.bbl"), vec![0x55u8; 30_000]).unwrap();
        make_fake_bbl(
            &msc_dir.join("btfl_002.bbl"),
            32_000,
            Some("2026-12-27T08:21:10.000+00:00"),
            b"flight_A",
        );
        make_fake_bbl(
            &msc_dir.join("btfl_003.bbl"),
            40_000,
            Some("2026-12-27T08:30:00.000+00:00"),
            b"flight_B",
        );

        let info = scan_msc_drive(&msc_dir, "BETAFLIGHT", 16 * 1024 * 1024, 8 * 1024 * 1024)
            .expect("MSC drive should be recognized");
        assert_eq!(info.files.len(), 2);
        assert_eq!(info.files[0].name, "btfl_002.bbl");
        assert_eq!(info.files[1].name, "btfl_003.bbl");
        assert_eq!(info.skipped.len(), 3);

        // First export: copied cleanly with SHA-256 verification
        let r1 = export_bbl_files(
            &msc_dir,
            &["btfl_002.bbl".into(), "btfl_003.bbl".into()],
            &dest_dir,
            Some(&info),
        )
        .unwrap();
        assert_eq!(r1.copied_count, 2);
        assert_eq!(r1.renamed_count, 0);
        assert_eq!(r1.skipped_count, 0);
        assert_eq!(
            sha256_file_hex(&dest_dir.join("btfl_002.bbl")).unwrap(),
            sha256_file_hex(&msc_dir.join("btfl_002.bbl")).unwrap()
        );

        // Second export of identical content: deduplicated & skipped
        let r2 =
            export_bbl_files(&msc_dir, &["btfl_002.bbl".into()], &dest_dir, Some(&info)).unwrap();
        assert_eq!(r2.skipped_count, 1);
        assert_eq!(r2.files[0].action, ExportAction::SkippedDuplicate);

        // Mutate btfl_002.bbl on MSC to simulate a new flight with same filename -> timestamp rename!
        make_fake_bbl(
            &msc_dir.join("btfl_002.bbl"),
            35_000,
            Some("2026-12-27T09:15:30.000+00:00"),
            b"flight_A_v2",
        );
        let info2 =
            scan_msc_drive(&msc_dir, "BETAFLIGHT", 16 * 1024 * 1024, 8 * 1024 * 1024).unwrap();
        let r3 =
            export_bbl_files(&msc_dir, &["btfl_002.bbl".into()], &dest_dir, Some(&info2)).unwrap();
        assert_eq!(r3.renamed_count, 1);
        assert_eq!(r3.files[0].action, ExportAction::RenamedCopied);
        assert!(r3.files[0].dest_name.starts_with("btfl_002_20261227_"));
        assert_eq!(
            sha256_file_hex(Path::new(&r3.files[0].dest_path)).unwrap(),
            sha256_file_hex(&msc_dir.join("btfl_002.bbl")).unwrap()
        );

        // Re-exporting that renamed flight again deduplicates against the timestamped copy!
        let r4 =
            export_bbl_files(&msc_dir, &["btfl_002.bbl".into()], &dest_dir, Some(&info2)).unwrap();
        assert_eq!(r4.skipped_count, 1);
        assert_eq!(r4.files[0].dest_name, r3.files[0].dest_name);

        // Security guards: path traversal, non-bbl extension, exporting back into MSC
        assert!(export_bbl_files(&msc_dir, &["../evil.bbl".into()], &dest_dir, None).is_err());
        assert!(export_bbl_files(&msc_dir, &["bad.exe".into()], &dest_dir, None).is_err());
        assert!(
            export_bbl_files(&msc_dir, &["btfl_002.bbl".into()], &msc_dir, Some(&info2)).is_err()
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn eject_lock_volume_three_retries_succeeds_and_fails_cleanly() {
        // Succeeds on 3rd attempt
        let mut attempts = 0usize;
        let mut dismounted = false;
        let mut removal_allowed = false;
        let mut ejected = false;
        run_lock_dismount_eject_sequence(
            3,
            Duration::from_millis(1),
            || {
                attempts += 1;
                attempts == 3
            },
            || dismounted = true,
            || removal_allowed = true,
            || {
                ejected = true;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(attempts, 3);
        assert!(dismounted && removal_allowed && ejected);

        // Fails cleanly after 3 failed locks without dismounting/ejecting
        let mut fail_attempts = 0usize;
        let mut bad_dismount = false;
        let mut bad_removal = false;
        let mut bad_eject = false;
        let err = run_lock_dismount_eject_sequence(
            3,
            Duration::from_millis(1),
            || {
                fail_attempts += 1;
                false
            },
            || bad_dismount = true,
            || bad_removal = true,
            || {
                bad_eject = true;
                Ok(())
            },
        )
        .unwrap_err();
        assert_eq!(fail_attempts, 3);
        assert!(!bad_dismount && !bad_removal && !bad_eject);
        assert!(err.to_string().contains("无法锁定"));
    }

    #[test]
    fn erase_state_machine_confirm_normal_false_ready_winerror121_and_timeout() {
        let make_mgr = |script: Vec<Result<(bool, u32)>>, timings: ManagerTimings| {
            let fc_st = Arc::new(Mutex::new(MockFcState {
                erase_script: script.into_iter().collect(),
                ..Default::default()
            }));
            let ser = Arc::new(MockSerialBackend {
                ports: vec![UsbSerialPortInfo {
                    port: "COM7".into(),
                    vid_pid: "VID_0483&PID_5740".into(),
                    desc: "STM32 VCP".into(),
                    priority: 100,
                }],
                fc_state: Arc::clone(&fc_st),
            });
            (
                FcBlackboxManager::with_backends(ser, Arc::new(MockMscBackend::empty()), timings),
                fc_st,
            )
        };

        let wait_terminal = |mgr: &FcBlackboxManager| -> FcStatus {
            let deadline = Instant::now() + Duration::from_secs(3);
            loop {
                let st = mgr.get_status(false);
                if matches!(st, FcStatus::EraseDone { .. } | FcStatus::EraseError { .. }) {
                    return st;
                }
                assert!(Instant::now() < deadline, "erase test timed out: {st:?}");
                std::thread::sleep(Duration::from_millis(10));
            }
        };

        // 1) Confirm=false, mismatched port, and already-empty flash rejected
        let (mgr_c, _) = make_mgr(vec![], fast_timings());
        assert!(mgr_c.start_erase_flash(false, "COM7").is_err());
        assert!(mgr_c.start_erase_flash(true, "COM88").is_err());
        let (mgr_empty, st_empty) = make_mgr(vec![], fast_timings());
        st_empty.lock().unwrap().flash_used = 0;
        assert!(matches!(
            mgr_empty.start_erase_flash(true, "COM7"),
            Err(FcError::SafetyBlocked(_))
        ));

        // 2) Normal erase: busy -> busy -> ready & used=0 -> EraseDone, then ack returns FcConnected
        let (mgr_ok, _) = make_mgr(
            vec![
                Ok((true, 2_000_000)), // initial probe
                Ok((false, 2_000_000)),
                Ok((false, 1_000_000)),
                Ok((true, 0)),
            ],
            fast_timings(),
        );
        let t_erase_start = Instant::now();
        mgr_ok.start_erase_flash(true, "COM7").unwrap();
        // Concurrent erase rejected with BusyConflict
        assert!(matches!(
            mgr_ok.start_erase_flash(true, "COM7"),
            Err(FcError::BusyConflict(_))
        ));
        let done = wait_terminal(&mgr_ok);
        assert!(
            t_erase_start.elapsed() >= Duration::from_millis(20),
            "erase must wait initial delay before finishing"
        );
        match done {
            FcStatus::EraseDone { erase, .. } => {
                assert_eq!(erase.status, EraseStatus::Done);
                assert_eq!(erase.current_used_bytes, 0);
            }
            other => panic!("expected EraseDone, got {other:?}"),
        }
        assert!(matches!(
            mgr_ok.get_status(true),
            FcStatus::FcConnected { .. }
        ));

        // 5b) Persistent busy (ready=false) beyond max_duration -> EraseError timeout
        let mut busy_to_script = vec![Ok((true, 2_000_000))];
        for _ in 0..80 {
            busy_to_script.push(Ok((false, 2_000_000)));
        }
        let mut short_t2 = fast_timings();
        short_t2.erase_max_duration = Duration::from_millis(120);
        let (mgr_bto, _) = make_mgr(busy_to_script, short_t2);
        mgr_bto.start_erase_flash(true, "COM7").unwrap();
        match wait_terminal(&mgr_bto) {
            FcStatus::EraseError { erase, .. } => {
                assert!(erase.error.unwrap().contains("擦除超时"));
            }
            other => panic!("expected EraseError busy-timeout, got {other:?}"),
        }

        // 3) False-ready: ready=true with used>0 repeatedly -> EraseError after false_ready_timeout
        let mut fr_script = vec![Ok((true, 2_000_000))];
        for _ in 0..30 {
            fr_script.push(Ok((true, 2_000_000)));
        }
        let (mgr_fr, _) = make_mgr(fr_script, fast_timings());
        mgr_fr.start_erase_flash(true, "COM7").unwrap();
        match wait_terminal(&mgr_fr) {
            FcStatus::EraseError { erase, .. } => {
                assert!(erase.error.unwrap().contains("未归零"));
            }
            other => panic!("expected EraseError for false-ready, got {other:?}"),
        }

        // 4) 12 consecutive transient WinError 121 write timeouts (simulating PY25Q128HA 16MB erase) -> recovers to EraseDone!
        let mut w121_script = vec![Ok((true, 2_000_000))];
        for _ in 0..12 {
            w121_script.push(Err(FcError::Io("WriteFile 失败 (WinError 121)".into())));
        }
        w121_script.push(Ok((true, 0)));
        let (mgr_w121, _) = make_mgr(w121_script, fast_timings());
        mgr_w121.start_erase_flash(true, "COM7").unwrap();
        match wait_terminal(&mgr_w121) {
            FcStatus::EraseDone { erase, .. } => {
                assert_eq!(erase.current_used_bytes, 0);
                assert!(erase.poll_count >= 13);
            }
            other => panic!("expected EraseDone after 12x WinError 121, got {other:?}"),
        }

        // 5) Persistent disconnect beyond max_duration -> EraseError timeout
        let mut to_script = vec![Ok((true, 2_000_000))];
        for _ in 0..80 {
            to_script.push(Err(FcError::Io("WriteFile 失败 (WinError 121)".into())));
        }
        let mut short_t = fast_timings();
        short_t.erase_max_duration = Duration::from_millis(140);
        let (mgr_to, _) = make_mgr(to_script, short_t);
        mgr_to.start_erase_flash(true, "COM7").unwrap();
        match wait_terminal(&mgr_to) {
            FcStatus::EraseError { erase, .. } => {
                assert!(erase.error.unwrap().contains("擦除超时"));
            }
            other => panic!("expected EraseError timeout, got {other:?}"),
        }
    }

    #[test]
    fn full_mock_workflow_fc_enter_msc_export_and_eject() {
        let tmp = fresh_temp_dir("full_workflow");
        let msc_dir = tmp.join("msc_vol");
        let dest_dir = tmp.join("export_out");
        fs::create_dir_all(&msc_dir).unwrap();
        fs::create_dir_all(&dest_dir).unwrap();
        make_fake_bbl(
            &msc_dir.join("btfl_007.bbl"),
            28_000,
            Some("2026-12-27T10:00:00.000+00:00"),
            b"wf_flight",
        );

        let fc_st = Arc::new(Mutex::new(MockFcState::default()));
        let ser = Arc::new(MockSerialBackend {
            ports: vec![UsbSerialPortInfo {
                port: "COM6".into(),
                vid_pid: "VID_0483&PID_5740".into(),
                desc: "STM32 VCP".into(),
                priority: 100,
            }],
            fc_state: Arc::clone(&fc_st),
        });
        let msc = Arc::new(MockMscBackend::empty());
        let mgr = FcBlackboxManager::with_backends(
            ser,
            Arc::clone(&msc) as Arc<dyn MscBackend>,
            fast_timings(),
        );

        // Step 1: FC connected
        match mgr.get_status(false) {
            FcStatus::FcConnected { fc, .. } => {
                assert_eq!(fc.port, "COM6");
                assert_eq!(fc.craft_name, "PAVO20_PRO_II");
                assert_eq!(fc.api_version, "1.47");
                assert!(!fc.armed);
            }
            other => panic!("expected FcConnected, got {other:?}"),
        }

        // Step 2: Enter MSC sends MSP_REBOOT(2)
        let ent = mgr.enter_msc(Some("COM6")).unwrap();
        assert!(ent.ok && ent.port == "COM6");
        assert!(
            fc_st
                .lock()
                .unwrap()
                .sent_cmds
                .iter()
                .any(|(c, p)| *c == 68 && p == &[2])
        );

        // Simulate Windows mounting MSC volume
        msc.drives.lock().unwrap().push(RemovableDriveInfo {
            root: msc_dir.to_string_lossy().to_string(),
            label: "BETAFLIGHT".into(),
            total_bytes: 16 * 1024 * 1024,
            free_bytes: 12 * 1024 * 1024,
        });

        let drive_str = match mgr.get_status(false) {
            FcStatus::MscMounted { msc: info, .. } => {
                assert_eq!(info.files.len(), 1);
                info.drive
            }
            other => panic!("expected MscMounted, got {other:?}"),
        };

        // Step 3: Export checked file & verify last_export summary
        let exp = mgr
            .export_selected(&drive_str, &["btfl_007.bbl".into()], &dest_dir)
            .unwrap();
        assert_eq!(exp.copied_count, 1);
        assert_eq!(exp.verified_count, 1);
        assert!(dest_dir.join("btfl_007.bbl").is_file());

        // Reject wrong drive path
        assert!(
            mgr.export_selected(r"Z:\", &["btfl_007.bbl".into()], &dest_dir)
                .is_err()
        );

        // Step 4: Safe eject invokes backend and returns hint
        let ej = mgr.eject_msc(&drive_str).unwrap();
        assert!(ej.ok && ej.ejected);
        assert_eq!(msc.eject_calls.load(Ordering::Relaxed), 1);

        // Unmount drive -> back to FcConnected with last_export preserved
        msc.drives.lock().unwrap().clear();
        match mgr.get_status(false) {
            FcStatus::FcConnected { last_export, .. } => {
                let le = last_export.expect("last_export should be preserved");
                assert_eq!(le.copied_count, 1);
                assert_eq!(le.files, vec!["btfl_007.bbl".to_string()]);
            }
            other => panic!("expected FcConnected after eject, got {other:?}"),
        }

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn concurrent_erase_and_status_polls_serialize_com_access_without_double_erase() {
        use std::sync::Barrier;
        use std::sync::atomic::AtomicBool;

        struct ExclusiveMockPort {
            state: Arc<Mutex<MockFcState>>,
            erase_started: Arc<AtomicBool>,
            rx_buf: VecDeque<u8>,
            in_use: Arc<AtomicBool>,
        }
        impl Drop for ExclusiveMockPort {
            fn drop(&mut self) {
                self.in_use.store(false, Ordering::Release);
            }
        }
        impl SerialPort for ExclusiveMockPort {
            fn purge(&mut self) {
                self.rx_buf.clear();
            }
            fn write(&mut self, data: &[u8]) -> Result<usize> {
                // Slow down probe slightly to maximize thread overlap if serialization were broken
                std::thread::sleep(Duration::from_millis(2));
                if data.len() < 6 || &data[0..3] != b"$M<" {
                    return Err(FcError::Msp("invalid request frame".into()));
                }
                let len = data[3] as usize;
                let cmd = data[4];
                let payload = data[5..5 + len].to_vec();
                let mut st = self.state.lock().unwrap();
                st.sent_cmds.push((cmd, payload));
                let reply = match cmd {
                    2 => make_reply(2, st.variant.as_bytes(), false),
                    1 => make_reply(1, &[0, 1, 47], false),
                    3 => make_reply(3, &[4, 5, 2], false),
                    4 => make_reply(4, b"BFP4", false),
                    10 => make_reply(10, b"PAVO20", false),
                    119 => make_reply(119, &st.box_ids, false),
                    101 => make_reply(101, &make_status_payload(0), false),
                    72 => {
                        self.erase_started.store(true, Ordering::Release);
                        make_reply(72, &[], false)
                    }
                    70 => {
                        if self.erase_started.load(Ordering::Acquire)
                            && let Some(step) = st.erase_script.pop_front()
                        {
                            match step {
                                Ok((rdy, used)) => make_reply(
                                    70,
                                    &make_flash_payload(rdy, true, st.flash_total, used),
                                    false,
                                ),
                                Err(e) => return Err(e),
                            }
                        } else {
                            make_reply(
                                70,
                                &make_flash_payload(
                                    st.flash_ready,
                                    st.flash_supported,
                                    st.flash_total,
                                    st.flash_used,
                                ),
                                false,
                            )
                        }
                    }
                    other => make_reply(other, &[], true),
                };
                self.rx_buf.extend(reply);
                Ok(data.len())
            }
            fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
                let mut n = 0;
                while n < buf.len() {
                    if let Some(b) = self.rx_buf.pop_front() {
                        buf[n] = b;
                        n += 1;
                    } else {
                        break;
                    }
                }
                Ok(n)
            }
        }

        struct ExclusiveMockBackend {
            ports: Vec<UsbSerialPortInfo>,
            fc_state: Arc<Mutex<MockFcState>>,
            erase_started: Arc<AtomicBool>,
            in_use: Arc<AtomicBool>,
            overlap_detected: Arc<AtomicBool>,
        }
        impl SerialBackend for ExclusiveMockBackend {
            fn list_usb_ports(&self) -> Vec<UsbSerialPortInfo> {
                self.ports.clone()
            }
            fn open_port(
                &self,
                port: &str,
                _baudrate: u32,
                _timeout_ms: u32,
            ) -> Result<Box<dyn SerialPort>> {
                if !self.ports.iter().any(|p| p.port == port) {
                    return Err(FcError::Io(format!("not found {port}")));
                }
                if self.in_use.swap(true, Ordering::AcqRel) {
                    self.overlap_detected.store(true, Ordering::Release);
                    return Err(FcError::SerialBusy(format!("concurrent open on {port}")));
                }
                Ok(Box::new(ExclusiveMockPort {
                    state: Arc::clone(&self.fc_state),
                    erase_started: Arc::clone(&self.erase_started),
                    rx_buf: VecDeque::new(),
                    in_use: Arc::clone(&self.in_use),
                }))
            }
        }

        let fc_st = Arc::new(Mutex::new(MockFcState {
            erase_script: vec![Ok((false, 2_000_000)), Ok((true, 0))]
                .into_iter()
                .collect(),
            ..Default::default()
        }));
        let overlap = Arc::new(AtomicBool::new(false));
        let ser = Arc::new(ExclusiveMockBackend {
            ports: vec![UsbSerialPortInfo {
                port: "COM8".into(),
                vid_pid: "VID_0483&PID_5740".into(),
                desc: "STM32 VCP".into(),
                priority: 100,
            }],
            fc_state: Arc::clone(&fc_st),
            erase_started: Arc::new(AtomicBool::new(false)),
            in_use: Arc::new(AtomicBool::new(false)),
            overlap_detected: Arc::clone(&overlap),
        });

        let mgr = FcBlackboxManager::with_backends(
            ser,
            Arc::new(MockMscBackend::empty()),
            fast_timings(),
        );

        // Race 2 concurrent `start_erase_flash` + 1 concurrent `get_status` behind a barrier
        let barrier = Arc::new(Barrier::new(3));
        let m1 = mgr.clone();
        let b1 = Arc::clone(&barrier);
        let t1 = std::thread::spawn(move || {
            b1.wait();
            m1.start_erase_flash(true, "COM8")
        });
        let m2 = mgr.clone();
        let b2 = Arc::clone(&barrier);
        let t2 = std::thread::spawn(move || {
            b2.wait();
            m2.start_erase_flash(true, "COM8")
        });
        let m3 = mgr.clone();
        let b3 = Arc::clone(&barrier);
        let t3 = std::thread::spawn(move || {
            b3.wait();
            m3.get_status(false)
        });

        let r1 = t1.join().unwrap();
        let r2 = t2.join().unwrap();
        let _st = t3.join().unwrap();

        let ok_cnt = usize::from(r1.is_ok()) + usize::from(r2.is_ok());
        let conflict_cnt = usize::from(matches!(r1, Err(FcError::BusyConflict(_))))
            + usize::from(matches!(r2, Err(FcError::BusyConflict(_))));
        assert_eq!(ok_cnt, 1, "r1={r1:?} r2={r2:?}");
        assert_eq!(conflict_cnt, 1, "r1={r1:?} r2={r2:?}");
        assert!(
            !overlap.load(Ordering::Acquire),
            "COM port opened concurrently!"
        );

        // Wait for erase completion and verify MSP_DATAFLASH_ERASE (72) was sent EXACTLY once
        let deadline = Instant::now() + Duration::from_secs(3);
        while matches!(mgr.get_status(false), FcStatus::Erasing { .. }) {
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(matches!(mgr.get_status(false), FcStatus::EraseDone { .. }));
        let erase_cmd_cnt = fc_st
            .lock()
            .unwrap()
            .sent_cmds
            .iter()
            .filter(|(c, _)| *c == MspCommand::DataflashErase.code())
            .count();
        assert_eq!(erase_cmd_cnt, 1);
    }
}
