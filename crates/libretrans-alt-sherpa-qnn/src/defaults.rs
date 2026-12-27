pub const STACK_ID: &str = "alt-sherpa-qnn";

pub mod env {
    pub const SOC: &str = "LIBRETRANS_SHERPA_QNN_SOC";
    pub const CHUNK_WINDOW_MS: &str = "LIBRETRANS_SHERPA_QNN_CHUNK_MS";
    pub const NMT_BACKEND: &str = "LIBRETRANS_SHERPA_QNN_NMT";
    pub const TTS_ENGINE: &str = "LIBRETRANS_SHERPA_QNN_TTS";
}

pub mod capabilities {
    pub const ESTIMATED_RAM_MB: u32 = 1150;
    pub const ESTIMATED_FIRST_AUDIO_MS: u32 = 680;
    pub const ESTIMATED_POWER_WATTS: f32 = 1.1;
    pub const STAGE_VAD: &str = "Ten-VAD / Silero lightweight frame gate";
    pub const STAGE_STT: &str = "sherpa-onnx streaming Zipformer/Paraformer (QNN HTP INT8)";
    pub const STAGE_TURN_TAKING: &str =
        "Streaming endpoint rule (trailing silence + PrefixStabilizer punctuation + hard cap)";
    pub const STAGE_TRANSLATION: &str =
        "Compact NMT (Bergamot fast pairs / NLLB-200-distilled-600M INT8 QNN)";
    pub const STAGE_TTS: &str = "sherpa-onnx VITS / Piper / Matcha-TTS clause-streaming 24 kHz";
}

pub mod qnn {
    pub const LIB_QNN_HTP: &str = "libQnnHtp.so";
    pub const LIB_QNN_HTP_PREPARE: &str = "libQnnHtpPrepare.so";
    pub const LIB_QNN_SYSTEM: &str = "libQnnSystem.so";

    pub const ARCH_V73: &str = "v73";
    pub const ARCH_V75: &str = "v75";
    pub const ARCH_V79: &str = "v79";
    pub const ARCH_V81: &str = "v81";

    pub const STUB_V73: &str = "libQnnHtpV73Stub.so";
    pub const STUB_V75: &str = "libQnnHtpV75Stub.so";
    pub const STUB_V79: &str = "libQnnHtpV79Stub.so";
    pub const STUB_V81: &str = "libQnnHtpV81Stub.so";

    pub const SKEL_V73: &str = "libQnnHtpV73Skel.so";
    pub const SKEL_V75: &str = "libQnnHtpV75Skel.so";
    pub const SKEL_V79: &str = "libQnnHtpV79Skel.so";
    pub const SKEL_V81: &str = "libQnnHtpV81Skel.so";

    pub const SOC_SM8550: &str = "sm8550";
    pub const SOC_SM8650: &str = "sm8650";
    pub const SOC_SM8750: &str = "sm8750";
    pub const SOC_CPU_FALLBACK: &str = "cpu-fallback";

    pub const QNN_SUBDIR: &str = "qnn";
    pub const CPU_SUBDIR: &str = "cpu";
    pub const CONTEXT_BIN_EXT: &str = "bin";
    pub const ONNX_EXT: &str = "onnx";

    pub const MIN_CHUNK_WINDOW_MS: u32 = 600;
    pub const DEFAULT_CHUNK_WINDOW_MS: u32 = 800;
    pub const MAX_CHUNK_WINDOW_MS: u32 = 1600;
    pub const THERMAL_FAIR_ADD_MS: u32 = 200;
    pub const THERMAL_SERIOUS_ADD_MS: u32 = 400;

    pub const LATENCY_MULT_SM8750: f32 = 0.85;
    pub const LATENCY_MULT_SM8650: f32 = 1.0;
    pub const LATENCY_MULT_SM8550: f32 = 1.15;
    pub const LATENCY_MULT_CPU_FALLBACK: f32 = 1.8;
}

pub mod models {
    pub const DEFAULT_MODEL_DIR: &str = "models/sherpa-qnn";
    pub const ZIPFORMER_STEM: &str = "sherpa-zipformer-int8";
    pub const BERGAMOT_STEM: &str = "bergamot-nmt-int8";
    pub const NLLB_STEM: &str = "nllb-200-distilled-600m-int8";
    pub const VITS_PIPER_STEM: &str = "vits-piper-24k";
    pub const MATCHA_TTS_STEM: &str = "matcha-tts-24k";
}

pub mod vad {
    pub const FRAME_SAMPLES_16K: usize = 256;
    pub const SPEECH_THRESHOLD: f32 = 0.45;
    pub const SILENCE_THRESHOLD: f32 = 0.25;
    pub const ENERGY_GAIN: f32 = 6.5;
    pub const SMOOTH_ALPHA: f32 = 0.65;
    pub const MIN_SPEECH_MS: u64 = 100;
    pub const TRAILING_SILENCE_MS: u32 = 320;
}

pub mod asr {
    pub const WAIT_K_WORDS: usize = 2;
    pub const MIN_CHUNK_SAMPLES: usize = 1600;
    pub const ENDPOINT_TRAILING_SILENCE_MS: u32 = 320;
    pub const ENDPOINT_PUNCT_SILENCE_MS: u32 = 180;
    pub const ENDPOINT_HARD_CAP_MS: u32 = 4000;
    pub const MIN_SPEECH_FOR_RESPONSE_MS: u64 = 600;
    pub const BACKCHANNEL_MAX_WORDS: usize = 2;
    pub const BACKCHANNEL_MAX_AUDIO_MS: u64 = 750;
    pub const PROB_STRONG_PUNCT: f32 = 0.94;
    pub const PROB_TRAILING_SILENCE: f32 = 0.86;
    pub const PROB_HARD_CAP: f32 = 0.98;
    pub const PROB_STABLE_TURN: f32 = 0.78;
    pub const PROB_INCOMPLETE: f32 = 0.32;
    pub const PROB_NO_SPEECH: f32 = 0.05;
    pub const BACKCHANNEL_PHRASES: &[&str] = &[
        "uh huh",
        "uh-huh",
        "mm",
        "mmm",
        "mhm",
        "yeah",
        "yep",
        "ok",
        "okay",
        "right",
        "aha",
        "hmm",
        "uh",
        "um",
    ];
    pub const CONTINUATION_WORDS: &[&str] = &[
        "and",
        "but",
        "or",
        "so",
        "because",
        "to",
        "the",
        "a",
        "an",
        "uh",
        "um",
        "er",
    ];
}

pub mod nmt {
    pub const BERGAMOT_ID: &str = "bergamot";
    pub const NLLB_ID: &str = "nllb-200-distilled-600m";
    pub const BERGAMOT_FAST_LANGS: &[&str] = &[
        "en", "es", "fr", "de", "pt", "it", "pl", "nl", "ru", "uk", "cs",
    ];
    pub const BERGAMOT_BASE_MS: u32 = 85;
    pub const NLLB_BASE_MS: u32 = 170;
    pub const MAX_CONTEXT_TURNS: usize = 4;
}

pub mod tts {
    pub const VITS_PIPER_ID: &str = "vits-piper";
    pub const MATCHA_ID: &str = "matcha-tts";
    pub const DEFAULT_VOICE: &str = "piper-default";
    pub const BASE_FREQ_HZ: f32 = 220.0;
    pub const VOICE_FREQ_STEP_HZ: f32 = 9.0;
    pub const VOICE_FREQ_MOD_HZ: f32 = 80.0;
    pub const CLAUSE_FREQ_STEP_HZ: f32 = 16.0;
    pub const MS_PER_WORD: u32 = 125;
    pub const MIN_CLAUSE_MS: u32 = 110;
    pub const MAX_CLAUSE_MS: u32 = 1100;
    pub const AMPLITUDE: f32 = 0.24;
}

pub mod metrics {
    pub const VAD_MS: u32 = 4;
    pub const STT_BASE_MS: u32 = 140;
    pub const EOU_MS: u32 = 12;
    pub const TTS_FIRST_CHUNK_MS: u32 = 135;
    pub const THERMAL_PENALTY_FAIR_MS: u32 = 45;
    pub const THERMAL_PENALTY_SERIOUS_MS: u32 = 110;
    pub const THERMAL_PENALTY_CRITICAL_MS: u32 = 210;
    pub const STREAMING_OVERLAP_DIVISOR: u32 = 2;
}
