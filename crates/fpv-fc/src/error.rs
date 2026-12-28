//! Error types for `fpv-fc` Betaflight Blackbox MSP / MSC operations.

use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum FcError {
    #[error("MSP 协议错误: {0}")]
    Msp(String),

    #[error("{0}")]
    SerialBusy(String),

    #[error("{0}")]
    BusyConflict(String),

    #[error("{0}")]
    InvalidInput(String),

    #[error("{0}")]
    SafetyBlocked(String),

    #[error("{0}")]
    Io(String),
}

pub type Result<T> = std::result::Result<T, FcError>;
