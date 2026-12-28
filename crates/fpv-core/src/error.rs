use thiserror::Error;

#[derive(Debug, Error)]
pub enum FpvError {
    #[error("I/O 错误: {0}")]
    Io(#[from] std::io::Error),

    #[error("黑匣子解码错误: {0}")]
    BblDecode(String),

    #[error("遥控器日志解析错误: {0}")]
    FlylogParse(String),

    #[error("MP4 容器错误: {0}")]
    Mp4(String),

    #[error("O4 陀螺仪提取错误: {0}")]
    O4Imu(String),

    #[error("自动对齐失败: {0}")]
    Alignment(String),

    #[error("音频合成错误: {0}")]
    Synth(String),

    #[error("ALAC 编码错误: {0}")]
    Alac(String),

    #[error("参数错误: {0}")]
    InvalidArgument(String),
}

pub type Result<T> = std::result::Result<T, FpvError>;
