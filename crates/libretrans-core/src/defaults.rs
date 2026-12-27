pub const RFC_VERSION: &str = "v3";

pub mod session {
    pub const MAX_DURATION_S: u64 = 1800;
    pub const MAX_DURATION_HARD_CAP_S: u64 = 3600;
}

pub mod turn_detection {
    pub const THRESHOLD: f32 = 0.5;
    pub const PREFIX_PADDING_MS: u32 = 300;
    pub const SILENCE_DURATION_MS: u32 = 350;
    pub const BARGE_IN_DELAY_MS: u32 = 0;
    pub const CREATE_RESPONSE: bool = true;

    pub const PREFIX_PADDING_MS_MAX: u32 = 1000;
    pub const SILENCE_DURATION_MS_MIN: u32 = 50;
    pub const SILENCE_DURATION_MS_MAX: u32 = 5000;
    pub const BARGE_IN_DELAY_MS_MAX: u32 = 1000;
}

pub mod vad {
    pub const SAMPLE_RATE: usize = 16_000;
    pub const WINDOW_SAMPLES: usize = 512;
    pub const CONTEXT_SAMPLES: usize = 64;
    pub const INPUT_SAMPLES: usize = CONTEXT_SAMPLES + WINDOW_SAMPLES;
    pub const FAILURE_THRESHOLD: u32 = 3;
    pub const NEG_THRESHOLD_DELTA: f32 = 0.15;
    pub const NEG_THRESHOLD_FLOOR: f32 = 0.01;
    pub const MIN_SPEECH_MS: u64 = 100;
    pub const MAX_SPEECH_S: f32 = 30.0;
}

pub mod eou {
    pub const P_THRESHOLD: f32 = 0.5;
    pub const MIN_DELAY_MS: u32 = 500;
    pub const MAX_DELAY_MS: u32 = 3000;
    pub const SILENCE_HARD_CAP_MS: u32 = 5000;
    pub const INFERENCE_TIMEOUT_MS: u32 = 250;
    pub const CONTEXT_TURNS: u32 = 4;
    pub const MAX_CONTEXT_TOKENS: u32 = 128;
    pub const AUDIO_WINDOW_MS: u32 = 8000;
    pub const CURVE_K: f32 = 12.0;
    pub const FAILURE_P_DEFAULT: f32 = 1.0;
    pub const FUSION_WEIGHT_TEXT: f32 = 0.5;
    pub const FUSION_RULE: &str = "gated";
    pub const MIN_SPEECH_FOR_RESPONSE_MS: u64 = 600;
    pub const EAGER_P_THRESHOLD: f32 = 0.5;
    pub const EAGER_P_THRESHOLD_DISABLED: f32 = 1.0;

    pub mod eagerness {
        pub const LOW: (f32, u32, u32) = (0.7, 800, 3000);
        pub const MEDIUM: (f32, u32, u32) = (0.5, 500, 2500);
        pub const HIGH: (f32, u32, u32) = (0.4, 300, 1500);
    }
}

pub mod stt {
    pub const SILENCE_PEAK_THRESHOLD: f32 = 0.005;
    pub const DEFAULT_CHUNK_WINDOW_MS: u32 = 800;
    pub const MAX_CHUNK_WINDOW_MS: u32 = 2400;
}

pub mod audio {
    pub const IN_SAMPLE_RATE: usize = 16_000;
    pub const TTS_SAMPLE_RATE: usize = 24_000;
    pub const OUT_SAMPLE_RATE: usize = 48_000;
    pub const FRAME_MS: usize = 20;
    pub const FRAME_SAMPLES_48K: usize = OUT_SAMPLE_RATE * FRAME_MS / 1000;
}

pub mod mobile_budget {
    pub const TARGET_FIRST_AUDIO_MS: u32 = 1500;
    pub const TARGET_MAX_RAM_MB: u32 = 3072;
    pub const TARGET_SUSTAINED_WATTS: f32 = 1.5;
    pub const FIRST_CLAUSE_MIN_WORDS: usize = 6;
}

pub mod env {
    pub const LIBRETRANS_STACK: &str = "LIBRETRANS_STACK";
    pub const LIBRETRANS_MODELS_DIR: &str = "LIBRETRANS_MODELS_DIR";
    pub const LIBRETRANS_SOURCE_LANG: &str = "LIBRETRANS_SOURCE_LANG";
    pub const LIBRETRANS_TARGET_LANG: &str = "LIBRETRANS_TARGET_LANG";
    pub const LIBRETRANS_BT_ROUTING: &str = "LIBRETRANS_BT_ROUTING";
    pub const LIBRETRANS_REAL_INFERENCE: &str = "LIBRETRANS_REAL_INFERENCE";
    pub const LIBRETRANS_WORKER_DIR: &str = "LIBRETRANS_WORKER_DIR";
    pub const LIBRETRANS_WORK_DIR: &str = "LIBRETRANS_WORK_DIR";
    pub const LIBRETRANS_SPEACHES_URL: &str = "LIBRETRANS_SPEACHES_URL";

    pub const ENABLE_ALT_SHERPA_QNN: &str = "LIBRETRANS_ENABLE_ALT_SHERPA_QNN";
    pub const ENABLE_ALT_HYMT_LLAMACPP: &str = "LIBRETRANS_ENABLE_ALT_HYMT_LLAMACPP";
    pub const ENABLE_ALT_LITERT_GEMMA: &str = "LIBRETRANS_ENABLE_ALT_LITERT_GEMMA";
    pub const ENABLE_ALT_HIBIKI_S2S: &str = "LIBRETRANS_ENABLE_ALT_HIBIKI_S2S";
    pub const ENABLE_ALT_SME2_EXECUTORCH: &str = "LIBRETRANS_ENABLE_ALT_SME2_EXECUTORCH";

    pub const COHERE_STT_MODEL: &str = "LIBRETRANS_COHERE_STT_MODEL";
    pub const COHERE_STT_ENDPOINT: &str = "LIBRETRANS_COHERE_STT_ENDPOINT";
    pub const LLM_BASE_URL: &str = "CHAT_COMPLETION_BASE_URL";
    pub const LLM_MODEL: &str = "DEFAULT_REALTIME_CONVERSATION_MODEL";
    pub const QWEN3_TTS_MODEL: &str = "QWEN3_TTS_MODEL";
    pub const EOU_KIND: &str = "EOU_KIND";
    pub const EOU_FUSION_RULE: &str = "EOU_FUSION_RULE";
}

pub fn env_flag_enabled(var: &str) -> bool {
    std::env::var(var)
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
        .unwrap_or(false)
}
