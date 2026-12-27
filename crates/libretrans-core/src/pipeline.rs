use std::fmt;

use crate::audio::{BluetoothAudioProfile, BluetoothRoutingPolicy};
use crate::types::{DurationMs, LangCode, MonoF32At16k, MonoF32At24k};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StackKind {
    DefaultSileroCohereEouLlmQwen3Tts,
    AltSherpaQnn,
    AltHyMtLlamaCpp,
    AltLiteRtGemma,
    AltHibikiS2s,
    AltSme2ExecuTorch,
}

impl StackKind {
    pub fn id(self) -> &'static str {
        match self {
            Self::DefaultSileroCohereEouLlmQwen3Tts => "default",
            Self::AltSherpaQnn => "alt-sherpa-qnn",
            Self::AltHyMtLlamaCpp => "alt-hymt-llamacpp",
            Self::AltLiteRtGemma => "alt-litert-gemma",
            Self::AltHibikiS2s => "alt-hibiki-s2s",
            Self::AltSme2ExecuTorch => "alt-sme2-executorch",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "default" | "silero-cohere-eou-llm-qwen3tts" => {
                Some(Self::DefaultSileroCohereEouLlmQwen3Tts)
            }
            "alt-sherpa-qnn" | "sherpa-qnn" | "sherpa" => Some(Self::AltSherpaQnn),
            "alt-hymt-llamacpp" | "hymt-llamacpp" | "hymt" => Some(Self::AltHyMtLlamaCpp),
            "alt-litert-gemma" | "litert-gemma" | "litert" => Some(Self::AltLiteRtGemma),
            "alt-hibiki-s2s" | "hibiki-s2s" | "hibiki" => Some(Self::AltHibikiS2s),
            "alt-sme2-executorch" | "sme2-executorch" | "sme2" => Some(Self::AltSme2ExecuTorch),
            _ => None,
        }
    }

    pub fn is_default(self) -> bool {
        matches!(self, Self::DefaultSileroCohereEouLlmQwen3Tts)
    }

    pub fn opt_in_env_var(self) -> Option<&'static str> {
        use crate::defaults::env;
        match self {
            Self::DefaultSileroCohereEouLlmQwen3Tts => None,
            Self::AltSherpaQnn => Some(env::ENABLE_ALT_SHERPA_QNN),
            Self::AltHyMtLlamaCpp => Some(env::ENABLE_ALT_HYMT_LLAMACPP),
            Self::AltLiteRtGemma => Some(env::ENABLE_ALT_LITERT_GEMMA),
            Self::AltHibikiS2s => Some(env::ENABLE_ALT_HIBIKI_S2S),
            Self::AltSme2ExecuTorch => Some(env::ENABLE_ALT_SME2_EXECUTORCH),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcceleratorTarget {
    CpuPortable,
    Armv9Sme2,
    QualcommHexagonHtp,
    MediaTekNeuroPilot,
    AppleNeuralEngine,
    CudaGpu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantizationProfile {
    Fp16,
    Int8PerChannel,
    MixedInt4Int8,
    Sub2BitSherry,
    Int8BackboneFp16Rvq,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ThermalStatus {
    Nominal,
    Fair,
    Serious,
    Critical,
}

#[derive(Clone, Debug)]
pub struct StackStageSummary {
    pub vad: &'static str,
    pub stt: &'static str,
    pub turn_taking: &'static str,
    pub translation: &'static str,
    pub tts: &'static str,
}

#[derive(Clone, Debug)]
pub struct StackCapabilities {
    pub kind: StackKind,
    pub enabled_by_default: bool,
    pub accelerator: AcceleratorTarget,
    pub quantization: QuantizationProfile,
    pub streaming_stt: bool,
    pub unified_speech_to_speech: bool,
    pub supports_voice_cloning: bool,
    pub supports_barge_in: bool,
    pub preferred_bluetooth: BluetoothAudioProfile,
    pub estimated_ram_mb: u32,
    pub estimated_first_audio_ms: u32,
    pub estimated_power_watts: f32,
    pub stages: StackStageSummary,
}

#[derive(Clone, Debug)]
pub struct TranslationRequest {
    pub source_lang: LangCode,
    pub target_lang: LangCode,
    pub audio: MonoF32At16k,
    pub transcript_hint: Option<String>,
    pub voice: Option<String>,
    pub thermal: ThermalStatus,
    pub bt_policy: BluetoothRoutingPolicy,
    pub peer_supports_le_audio: bool,
    pub has_nearby_peer: bool,
}

impl TranslationRequest {
    pub fn new(
        source_lang: impl Into<String>,
        target_lang: impl Into<String>,
        audio: MonoF32At16k,
    ) -> Self {
        Self {
            source_lang: LangCode::new(source_lang),
            target_lang: LangCode::new(target_lang),
            audio,
            transcript_hint: None,
            voice: None,
            thermal: ThermalStatus::Nominal,
            bt_policy: BluetoothRoutingPolicy::default(),
            peer_supports_le_audio: false,
            has_nearby_peer: false,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct PipelineMetrics {
    pub vad_ms: u32,
    pub stt_ms: u32,
    pub eou_ms: u32,
    pub translation_ms: u32,
    pub tts_first_chunk_ms: u32,
    pub first_audio_ms: u32,
    pub total_ms: u32,
    pub peak_ram_mb: u32,
    pub thermal_throttled: bool,
}

#[derive(Clone, Debug)]
pub struct TurnOutput {
    pub stack: StackKind,
    pub source_transcript: String,
    pub translated_text: String,
    pub emitted_clauses: Vec<String>,
    pub audio_24k: MonoF32At24k,
    pub eou_probability: f32,
    pub committed_delay_ms: DurationMs,
    pub negotiated_bt: BluetoothAudioProfile,
    pub metrics: PipelineMetrics,
    pub bailed_backchannel: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum VadEvent {
    SpeechStarted { audio_start_ms: u64 },
    SpeechStopped { audio_end_ms: u64 },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PipelineError {
    Disabled { stack: &'static str, env_var: &'static str },
    InvalidConfig(String),
    AudioTooShort { ms: u64, min_ms: u64 },
    UnsupportedLanguagePair { source: String, target: String },
    RuntimeUnavailable(String),
    BargeInInterrupted,
}

impl fmt::Display for PipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Disabled { stack, env_var } => write!(
                f,
                "stack {stack} is disabled by default; set {env_var}=1 (or LIBRETRANS_STACK={stack}) to enable"
            ),
            Self::InvalidConfig(msg) => write!(f, "invalid config: {msg}"),
            Self::AudioTooShort { ms, min_ms } => {
                write!(f, "audio too short: {ms}ms < {min_ms}ms")
            }
            Self::UnsupportedLanguagePair { source, target } => {
                write!(f, "unsupported language pair: {source} -> {target}")
            }
            Self::RuntimeUnavailable(msg) => write!(f, "runtime unavailable: {msg}"),
            Self::BargeInInterrupted => write!(f, "turn interrupted by barge-in"),
        }
    }
}

impl std::error::Error for PipelineError {}

pub trait TranslationStack: Send + Sync {
    fn kind(&self) -> StackKind;
    fn capabilities(&self) -> StackCapabilities;
    fn is_enabled(&self) -> bool;
    fn translate_turn(&mut self, req: &TranslationRequest) -> Result<TurnOutput, PipelineError>;
    fn interrupt_barge_in(&mut self) -> u64;
    fn reset(&mut self);
}
