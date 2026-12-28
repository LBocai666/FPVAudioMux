//! Compile-time whitelisted Betaflight MSP v1 framing and decoders.
//!
//! Hard safety red line:
//! Only the 10 variants of [`MspCommand`] can ever be packed or sent. It is impossible at
//! compile time to construct or transmit any PID, port, mode, CLI, or EEPROM-save command,
//! or to invoke `MSP_REBOOT` with any target other than MSC (`2`), or to attach payload bytes
//! to `MSP_DATAFLASH_ERASE`.

use serde::{Deserialize, Serialize};

use crate::error::{FcError, Result};

/// Compile-time sealed whitelist of MSP v1 commands allowed by FPV Audio Mux.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MspCommand {
    /// `MSP_API_VERSION` (1) — read-only
    ApiVersion,
    /// `MSP_FC_VARIANT` (2) — read-only
    FcVariant,
    /// `MSP_FC_VERSION` (3) — read-only
    FcVersion,
    /// `MSP_BOARD_INFO` (4) — read-only
    BoardInfo,
    /// `MSP_NAME` (10) — read-only
    Name,
    /// `MSP_REBOOT` (68) with hardcoded payload `[2]` (`MSP_REBOOT_MSC`)
    RebootMsc,
    /// `MSP_DATAFLASH_SUMMARY` (70) — read-only
    DataflashSummary,
    /// `MSP_DATAFLASH_ERASE` (72) with hardcoded empty payload `[]`
    DataflashErase,
    /// `MSP_STATUS` (101) — read-only
    Status,
    /// `MSP_BOXIDS` (119) — read-only
    BoxIds,
}

impl MspCommand {
    pub const ALL: [Self; 10] = [
        Self::ApiVersion,
        Self::FcVariant,
        Self::FcVersion,
        Self::BoardInfo,
        Self::Name,
        Self::RebootMsc,
        Self::DataflashSummary,
        Self::DataflashErase,
        Self::Status,
        Self::BoxIds,
    ];

    #[inline]
    pub const fn code(self) -> u8 {
        match self {
            Self::ApiVersion => 1,
            Self::FcVariant => 2,
            Self::FcVersion => 3,
            Self::BoardInfo => 4,
            Self::Name => 10,
            Self::RebootMsc => 68,
            Self::DataflashSummary => 70,
            Self::DataflashErase => 72,
            Self::Status => 101,
            Self::BoxIds => 119,
        }
    }

    #[inline]
    pub const fn fixed_payload(self) -> &'static [u8] {
        match self {
            Self::RebootMsc => &[2u8], // MSP_REBOOT_MSC = 2
            _ => &[],
        }
    }

    #[inline]
    pub const fn is_read_only(self) -> bool {
        !matches!(self, Self::RebootMsc | Self::DataflashErase)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DataflashSummary {
    pub ready: bool,
    pub supported: bool,
    pub sectors: u32,
    pub total_bytes: u32,
    pub used_bytes: u32,
    pub used_pct: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoardInfo {
    pub board_id: String,
    pub target_name: String,
    pub board_name: String,
}

#[inline]
pub fn xor_checksum(length: u8, cmd: u8, payload: &[u8]) -> u8 {
    let mut chk = length ^ cmd;
    for &b in payload {
        chk ^= b;
    }
    chk
}

/// Pack a whitelisted MSP v1 request frame (`$M<`).
///
/// Because `cmd` is the sealed [`MspCommand`] enum and payloads are fixed at compile time,
/// arbitrary command codes or payloads cannot be constructed.
pub fn pack_msp_v1(cmd: MspCommand) -> Vec<u8> {
    let payload = cmd.fixed_payload();
    let len = payload.len() as u8;
    let code = cmd.code();
    let chk = xor_checksum(len, code, payload);
    let mut out = Vec::with_capacity(6 + payload.len());
    out.extend_from_slice(b"$M<");
    out.push(len);
    out.push(code);
    out.extend_from_slice(payload);
    out.push(chk);
    out
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Parse the first valid MSP v1 response frame (`$M>` / `$M!`) from `buf`.
pub fn parse_msp_v1(buf: &[u8], expected_cmd: Option<u8>) -> Result<(u8, Vec<u8>)> {
    let idx_ok = find_subslice(buf, b"$M>");
    let idx_err = find_subslice(buf, b"$M!");
    let (idx, is_err) = match (idx_ok, idx_err) {
        (Some(o), Some(e)) => {
            if o <= e {
                (o, false)
            } else {
                (e, true)
            }
        }
        (Some(o), None) => (o, false),
        (None, Some(e)) => (e, true),
        (None, None) => return Err(FcError::Msp("未收到有效的 MSP v1 回复帧头".into())),
    };

    if idx + 6 > buf.len() {
        return Err(FcError::Msp("MSP 回复帧头不完整".into()));
    }
    let length = buf[idx + 3] as usize;
    let cmd = buf[idx + 4];
    let frame_end = idx + 6 + length;
    if frame_end > buf.len() {
        return Err(FcError::Msp("MSP 回复帧体截断".into()));
    }
    let payload = &buf[idx + 5..idx + 5 + length];
    let chk_recv = buf[idx + 5 + length];
    let chk_calc = xor_checksum(length as u8, cmd, payload);
    if chk_recv != chk_calc {
        return Err(FcError::Msp(format!(
            "MSP 校验和错误 (cmd={cmd}, recv=0x{chk_recv:02x}, calc=0x{chk_calc:02x})"
        )));
    }
    if is_err {
        return Err(FcError::Msp(format!("飞控拒绝执行 MSP 命令 {cmd}")));
    }
    if let Some(exp) = expected_cmd
        && cmd != exp
    {
        return Err(FcError::Msp(format!(
            "MSP 回复命令不匹配: 期望 {exp}, 实际 {cmd}"
        )));
    }
    Ok((cmd, payload.to_vec()))
}

/// Decode `MSP_DATAFLASH_SUMMARY` (cmd 70) response.
pub fn parse_dataflash_summary(payload: &[u8]) -> Result<DataflashSummary> {
    if payload.len() < 13 {
        return Err(FcError::Msp(format!(
            "MSP_DATAFLASH_SUMMARY 长度不足 ({} < 13)",
            payload.len()
        )));
    }
    let flags = payload[0];
    let sectors = u32::from_le_bytes(payload[1..5].try_into().unwrap());
    let total_bytes = u32::from_le_bytes(payload[5..9].try_into().unwrap());
    let used_bytes = u32::from_le_bytes(payload[9..13].try_into().unwrap());
    let ready = (flags & 0x01) != 0;
    let supported = (flags & 0x02) != 0;
    let used_pct = if total_bytes > 0 {
        ((f64::from(used_bytes) / f64::from(total_bytes)) * 10000.0).round() / 100.0
    } else {
        0.0
    };
    Ok(DataflashSummary {
        ready,
        supported,
        sectors,
        total_bytes,
        used_bytes,
        used_pct,
    })
}

/// Decode `MSP_BOARD_INFO` (cmd 4) safely across Betaflight versions.
pub fn parse_board_info(payload: &[u8]) -> BoardInfo {
    if payload.len() < 4 {
        return BoardInfo {
            board_id: String::new(),
            target_name: String::new(),
            board_name: String::new(),
        };
    }
    let board_id = String::from_utf8_lossy(&payload[..4])
        .trim_matches(|c: char| c == '\0' || c == ' ')
        .to_string();
    let mut target_name = String::new();
    let mut board_name = String::new();
    if payload.len() >= 9 {
        let tlen = payload[8] as usize;
        let mut pos = 9;
        if tlen > 0 && pos + tlen <= payload.len() {
            target_name = String::from_utf8_lossy(&payload[pos..pos + tlen])
                .trim_matches(|c: char| c == '\0' || c == ' ')
                .to_string();
            pos += tlen;
            if pos < payload.len() {
                let blen = payload[pos] as usize;
                pos += 1;
                if blen > 0 && pos + blen <= payload.len() {
                    board_name = String::from_utf8_lossy(&payload[pos..pos + blen])
                        .trim_matches(|c: char| c == '\0' || c == ' ')
                        .to_string();
                }
            }
        }
    }
    let final_board_name = if !board_name.is_empty() {
        board_name
    } else if !target_name.is_empty() {
        target_name.clone()
    } else {
        board_id.clone()
    };
    BoardInfo {
        board_id,
        target_name,
        board_name: final_board_name,
    }
}

/// Check armed state via `BOXARM` permanent ID (`0`) dynamically located in `MSP_BOXIDS`,
/// crossed with `flightModeFlags` in `MSP_STATUS`.
pub fn is_armed_from_status(box_ids_payload: &[u8], status_payload: &[u8]) -> Result<bool> {
    if status_payload.len() < 10 {
        return Err(FcError::Msp(format!(
            "MSP_STATUS 长度不足 ({} < 10)",
            status_payload.len()
        )));
    }
    let flight_mode_flags = u32::from_le_bytes(status_payload[6..10].try_into().unwrap());
    if let Some(arm_bit) = box_ids_payload.iter().position(|&id| id == 0) {
        if arm_bit < 32 {
            return Ok((flight_mode_flags & (1u32 << arm_bit)) != 0);
        }
        return Ok(false);
    }
    Ok((flight_mode_flags & 0x01) != 0)
}
