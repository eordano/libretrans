use libretrans_core::defaults::env;

pub const STACK_ID: &str = "alt-hibiki-s2s";
pub const OPT_IN_ENV: &str = env::ENABLE_ALT_HIBIKI_S2S;

pub const ENV_VARIANT: &str = "LIBRETRANS_HIBIKI_VARIANT";
pub const ENV_CFG_SCALE: &str = "LIBRETRANS_HIBIKI_CFG_SCALE";
pub const ENV_DELAY_FRAMES: &str = "LIBRETRANS_HIBIKI_DELAY_FRAMES";
pub const ENV_RVQ_CODEBOOKS: &str = "LIBRETRANS_HIBIKI_RVQ_CODEBOOKS";

pub const DEFAULT_FRAME_RATE_HZ: f32 = 12.5;
pub const MIN_FRAME_RATE_HZ: f32 = 1.0;
pub const MAX_FRAME_RATE_HZ: f32 = 100.0;
pub const FRAME_DURATION_MS: u64 = 80;
pub const IN_SAMPLE_RATE: usize = 16_000;
pub const OUT_SAMPLE_RATE: usize = 24_000;
pub const IN_SAMPLES_PER_FRAME: usize = 1280;
pub const OUT_SAMPLES_PER_FRAME: usize = 1920;

pub const DEFAULT_RVQ_CODEBOOKS: usize = 8;
pub const MIN_RVQ_CODEBOOKS: usize = 1;
pub const MAX_RVQ_CODEBOOKS: usize = 16;
pub const RVQ_CODEBOOK_SIZE: u16 = 2048;
pub const RVQ_RING_CAPACITY_FRAMES: usize = 64;

pub const SILENCE_TOKEN: u16 = 0;
pub const ENERGY_LEVELS: u16 = 1024;
pub const MAX_ENERGY_RMS: f32 = 1.0;
pub const MIN_VOICED_RMS: f32 = 0.004;

pub const FP16_MAX_ABS: f32 = 65_504.0;
pub const FP16_MIN_NORMAL: f32 = 6.103_515_6e-5;
pub const FP16_MANTISSA_SCALE: f32 = 1024.0;
pub const INT8_QUANT_MAX: f32 = 127.0;

pub const PITCH_MIN_HZ: f32 = 75.0;
pub const PITCH_MAX_HZ: f32 = 420.0;
pub const PITCH_DEFAULT_HZ: f32 = 175.0;
pub const PITCH_SMOOTHING_ALPHA: f32 = 0.35;
pub const PITCH_AUTOCORR_MIN: f32 = 0.25;

pub const HARMONIC_BASE_WEIGHT: f32 = 0.12;
pub const HARMONIC_TOKEN_WEIGHT: f32 = 0.28;
pub const HARMONIC_FALLOFF_BASE: f32 = 1.0;

pub const DEFAULT_CFG_SCALE: f32 = 1.5;
pub const MIN_CFG_SCALE: f32 = 1.0;
pub const MAX_CFG_SCALE: f32 = 3.0;
pub const CFG_PROSODY_AT_MIN: f32 = 0.85;
pub const CFG_PROSODY_AT_MAX: f32 = 0.35;
pub const CFG_LINGUISTIC_AT_MIN: f32 = 0.50;
pub const CFG_LINGUISTIC_AT_MAX: f32 = 1.00;

pub const DEFAULT_DELAY_FRAMES: usize = 10;
pub const MIN_DELAY_FRAMES: usize = 1;
pub const MAX_DELAY_FRAMES: usize = 40;
pub const THERMAL_FAIR_EXTRA_DELAY_FRAMES: usize = 2;
pub const THERMAL_SERIOUS_EXTRA_DELAY_FRAMES: usize = 4;
pub const THERMAL_CRITICAL_EXTRA_DELAY_FRAMES: usize = 8;

pub const CAP_ESTIMATED_RAM_MB: u32 = 1650;
pub const CAP_HIBIKI_2B_RAM_MB: u32 = 2550;
pub const CAP_ESTIMATED_FIRST_AUDIO_MS: u32 = 560;
pub const CAP_ESTIMATED_POWER_WATTS: f32 = 1.3;

pub const HIBIKI_1B_STEP_MS: u32 = 18;
pub const HIBIKI_2B_STEP_MS: u32 = 28;
pub const VAD_OVERHEAD_MS: u32 = 4;
pub const EOU_IMPLICIT_MS: u32 = 12;
pub const THERMAL_SERIOUS_PENALTY_MS: u32 = 110;
pub const THERMAL_CRITICAL_PENALTY_MS: u32 = 220;
pub const EOU_CONFIDENT_PROBABILITY: f32 = 0.92;
pub const EOU_SILENT_PROBABILITY: f32 = 0.12;
pub const MIN_SPEECH_RMS_FOR_TURN: f32 = 0.005;

pub const STAGE_VAD: &str = "Implicit 12.5 Hz Mimi Codec Activity Gate";
pub const STAGE_STT: &str = "Unified Mimi 12.5 Hz Audio Tokenizer (FP16 RVQ)";
pub const STAGE_TURN_TAKING: &str = "Frame-Synchronous Delay-Offset Inner-Monologue Gate";
pub const STAGE_TRANSLATION: &str = "Hibiki Multistream INT8 Transformer Backbone (CFG-Guided)";
pub const STAGE_TTS: &str = "Mimi 8-Codebook FP16 RVQ 24 kHz Waveform Decoder";

pub const VARIANT_1B_ID: &str = "hibiki-1b-mobile";
pub const VARIANT_2B_ID: &str = "hibiki-2b-high-fidelity";

pub const PRIMARY_HUB_LANG: &str = "en";
pub const SUPPORTED_PAIR_LANGUAGES: &[&str] = &["fr", "es", "de", "pt", "it", "ja"];

pub const MIN_CLAUSE_WORDS: usize = 4;
