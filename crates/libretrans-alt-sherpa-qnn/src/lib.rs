pub mod asr;
pub mod defaults;
pub mod nmt;
pub mod qnn;
pub mod stack;
pub mod tts;

pub const STACK_ID: &str = defaults::STACK_ID;
pub const OPT_IN_ENV: &str = libretrans_core::defaults::env::ENABLE_ALT_SHERPA_QNN;

pub use asr::{
    EndpointVerdict, FrameVadGate, SpeechSpan, StreamingAsrResult, ZipformerAsrConfig,
    ZipformerStreamingAsr,
};
pub use nmt::{CompactNmtConfig, CompactNmtEngine, CompactNmtTranslator, TranslationResult};
pub use qnn::{
    context_binary_path_for_arch, thermal_chunk_window_ms, HexagonHtpArch, QnnExecutionContext,
    SnapdragonSoc,
};
pub use stack::{is_enabled_in_env, SherpaQnnConfig, SherpaQnnStack};
pub use tts::{SherpaClauseTts, SherpaTtsConfig, SherpaTtsEngine};
