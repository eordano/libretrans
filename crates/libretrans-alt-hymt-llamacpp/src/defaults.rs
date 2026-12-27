pub const STACK_ID: &str = "alt-hymt-llamacpp";
pub const OPT_IN_ENV: &str = libretrans_core::defaults::env::ENABLE_ALT_HYMT_LLAMACPP;

pub mod capabilities {
    pub const ENABLED_BY_DEFAULT: bool = false;
    pub const STREAMING_STT: bool = false;
    pub const UNIFIED_SPEECH_TO_SPEECH: bool = false;
    pub const SUPPORTS_VOICE_CLONING: bool = false;
    pub const SUPPORTS_BARGE_IN: bool = true;
    pub const ESTIMATED_RAM_MB: u32 = 1350;
    pub const ESTIMATED_FIRST_AUDIO_MS: u32 = 920;
    pub const ESTIMATED_POWER_WATTS: f32 = 1.4;

    pub const STAGE_VAD: &str = "Silero / RMS energy pre-gate";
    pub const STAGE_STT: &str = "whisper.cpp GGML (Vulkan/Hexagon/CoreML/CPU)";
    pub const STAGE_TURN_TAKING: &str = "VAD silence + punctuation/clause EOU (sigmoid_lerp)";
    pub const STAGE_TRANSLATION: &str = "Tencent HY-MT2 1.8B via llama.cpp (Hexagon HTP prefill + Sherry 1.25-bit/Q4_K_M)";
    pub const STAGE_TTS: &str = "Kokoro-82M v1.0 ONNX clause-streaming 24 kHz";
}

pub mod env {
    pub const HYMT_QUANT_PROFILE: &str = "LIBRETRANS_HYMT_QUANT_PROFILE";
    pub const HYMT_VERSION: &str = "LIBRETRANS_HYMT_VERSION";
    pub const HYMT_HEXAGON_PREFILL: &str = "LIBRETRANS_HYMT_HEXAGON_PREFILL";
    pub const KOKORO_VOICE: &str = "LIBRETRANS_KOKORO_VOICE";
    pub const WHISPER_BACKEND: &str = "LIBRETRANS_WHISPER_BACKEND";
    pub const WHISPER_MODEL: &str = "LIBRETRANS_WHISPER_MODEL";
}

pub mod whisper {
    pub const DEFAULT_MODEL_PATH: &str = "ggml-base-q5_1.bin";
    pub const DEFAULT_THREADS: u32 = 4;
    pub const DEFAULT_USE_FLASH_ATTN: bool = true;
    pub const DEFAULT_AUTO_DETECT_LANG: bool = true;
    pub const SILENCE_PEAK_THRESHOLD: f32 = libretrans_core::defaults::stt::SILENCE_PEAK_THRESHOLD;
    pub const RMS_GATE_THRESHOLD: f32 = 0.0025;
    pub const NO_SPEECH_THRESHOLD: f32 = 0.65;
    pub const NO_SPEECH_PROB_SILENT: f32 = 0.99;
    pub const NO_SPEECH_PROB_SPEECH: f32 = 0.03;
    pub const VAD_ENERGY_SCALE: f32 = 6.0;
    pub const VAD_SMOOTHING_ALPHA: f32 = 0.7;
    pub const VAD_THRESHOLD: f32 = libretrans_core::defaults::turn_detection::THRESHOLD;
    pub const VAD_NEG_THRESHOLD: f32 = 0.35;
    pub const VAD_WINDOW_SAMPLES: usize = libretrans_core::defaults::vad::WINDOW_SAMPLES;
    pub const VAD_SAMPLE_RATE: usize = libretrans_core::defaults::vad::SAMPLE_RATE;
    pub const VAD_MIN_SPEECH_MS: u64 = libretrans_core::defaults::vad::MIN_SPEECH_MS;
    pub const VAD_MIN_SILENCE_MS: u64 = 240;
    pub const BACKEND_SPEED_HEXAGON: f32 = 1.35;
    pub const BACKEND_SPEED_VULKAN: f32 = 1.25;
    pub const BACKEND_SPEED_COREML: f32 = 1.30;
    pub const BACKEND_SPEED_CPU: f32 = 1.00;
    pub const BASE_STT_LATENCY_MS: u32 = 210;
}

pub mod eou {
    pub const P_THRESHOLD: f32 = libretrans_core::defaults::eou::P_THRESHOLD;
    pub const P_MAX: f32 = 1.0;
    pub const MIN_DELAY_MS: u64 = 350;
    pub const MAX_DELAY_MS: u64 = 2200;
    pub const SILENCE_HARD_CAP_MS: u64 = libretrans_core::defaults::eou::SILENCE_HARD_CAP_MS as u64;
    pub const MIN_SPEECH_FOR_RESPONSE_MS: u64 =
        libretrans_core::defaults::eou::MIN_SPEECH_FOR_RESPONSE_MS;
    pub const WEIGHT_PUNCTUATION: f32 = 0.65;
    pub const WEIGHT_SILENCE: f32 = 0.35;
    pub const SCORE_STRONG_TERMINATOR: f32 = 0.96;
    pub const SCORE_SOFT_TERMINATOR: f32 = 0.64;
    pub const SCORE_FILLER: f32 = 0.12;
    pub const SCORE_CONTINUATION: f32 = 0.28;
    pub const SCORE_NEUTRAL_TEXT: f32 = 0.74;
    pub const SCORE_EMPTY_TEXT: f32 = 0.45;
    pub const TAIL_RATIO_CLAMP_MAX: f32 = 2.0;
    pub const TAIL_SILENCE_FACTOR: f32 = 0.45;
    pub const SILENCE_SCORE_MIN: f32 = 0.15;
    pub const SILENCE_SCORE_MAX: f32 = 0.96;
    pub const MIN_TAIL_SAMPLES: usize = 1600;
    pub const MIN_BODY_RMS: f32 = 1e-4;
    pub const EOU_LATENCY_MS: u32 = 12;
}

pub mod hymt {
    pub const BASE_RUNTIME_RAM_MB: u32 = 750;
    pub const KV_CACHE_RAM_HYMT2_MB: u32 = 160;
    pub const KV_CACHE_RAM_HYMT3_MB: u32 = 420;

    pub const WEIGHTS_RAM_HYMT2_SHERRY_MB: u32 = 440;
    pub const WEIGHTS_RAM_HYMT2_Q4KM_MB: u32 = 1100;
    pub const WEIGHTS_RAM_HYMT2_Q80_MB: u32 = 1950;

    pub const WEIGHTS_RAM_HYMT3_SHERRY_MB: u32 = 1450;
    pub const WEIGHTS_RAM_HYMT3_Q4KM_MB: u32 = 4300;
    pub const WEIGHTS_RAM_HYMT3_Q80_MB: u32 = 7600;

    pub const BITS_SHERRY_125: f32 = 1.25;
    pub const BITS_Q4_K_M: f32 = 4.5;
    pub const BITS_Q8_0: f32 = 8.5;

    pub const PREFILL_TPS_HYMT2_HEXAGON_SHERRY: f32 = 620.0;
    pub const PREFILL_TPS_HYMT2_HEXAGON_Q4KM: f32 = 480.0;
    pub const PREFILL_TPS_HYMT2_HEXAGON_Q80: f32 = 310.0;
    pub const PREFILL_TPS_HYMT2_CPU_SHERRY: f32 = 190.0;
    pub const PREFILL_TPS_HYMT2_CPU_Q4KM: f32 = 145.0;
    pub const PREFILL_TPS_HYMT2_CPU_Q80: f32 = 95.0;

    pub const DECODE_TPS_HYMT2_SHERRY: f32 = 58.0;
    pub const DECODE_TPS_HYMT2_Q4KM: f32 = 44.0;
    pub const DECODE_TPS_HYMT2_Q80: f32 = 28.0;

    pub const HYMT3_SPEED_DIVISOR: f32 = 2.8;

    pub const KV_MAX_TURNS: usize = 6;
    pub const KV_MAX_TOKENS: usize = 512;
    pub const AVG_CHARS_PER_TOKEN: usize = 4;

    pub const HEXAGON_DSP_DOMAIN: &str = "cdsp";
    pub const HEXAGON_SKELETON_LIB: &str = "libggml-hexagon-htp-skel.so";
    pub const HEXAGON_HTP_ARCH: &str = "v75";
    pub const HEXAGON_PREFILL_CHUNK_NOMINAL: u32 = 256;
    pub const HEXAGON_PREFILL_CHUNK_THROTTLED: u32 = 128;
    pub const HEXAGON_FASTRPC_UNSIGNED_PD_FLAG: u32 = 0x0001;
    pub const HEXAGON_FASTRPC_QOS_HIGH_FLAG: u32 = 0x0004;
    pub const HEXAGON_FASTRPC_QOS_LOW_POWER_FLAG: u32 = 0x0008;
    pub const DECODE_BACKEND_HYBRID: &str = "cpu+vulkan";
    pub const DECODE_BACKEND_CPU_ONLY: &str = "cpu";

    pub const HYMT2_LANG_COUNT: usize = 33;
    pub const HYMT3_LANG_COUNT: usize = 102;

    pub const HYMT2_LANGS: [&str; HYMT2_LANG_COUNT] = [
        "ar", "bg", "cs", "da", "de", "el", "en", "es", "fa", "fi", "fr", "he", "hi", "hr", "hu",
        "id", "it", "ja", "ko", "ms", "nl", "no", "pl", "pt", "ro", "ru", "sk", "sv", "th", "tr",
        "uk", "vi", "zh",
    ];

    pub const HYMT3_EXTRA_LANGS: [&str; HYMT3_LANG_COUNT - HYMT2_LANG_COUNT] = [
        "af", "am", "as", "az", "be", "bn", "bs", "ca", "ceb", "co", "cy", "eo", "et", "eu",
        "fil", "fy", "ga", "gd", "gl", "gu", "ha", "haw", "ht", "hy", "ig", "is", "jv", "ka",
        "kk", "km", "kn", "ku", "ky", "la", "lb", "lo", "lt", "lv", "mg", "mi", "mk", "ml", "mn",
        "mr", "mt", "my", "ne", "ny", "or", "pa", "ps", "rw", "sd", "si", "sl", "sm", "sn", "so",
        "sq", "sr", "st", "su", "sw", "ta", "te", "tg", "tk", "tl", "ur",
    ];
}

pub mod kokoro {
    pub const MODEL_PATH: &str = "kokoro-v1.0.onnx";
    pub const MAX_PHONEME_LENGTH: usize = 510;
    pub const SAMPLE_RATE: u32 = libretrans_core::defaults::audio::TTS_SAMPLE_RATE as u32;
    pub const DEFAULT_VOICE: &str = "af_heart";
    pub const DEFAULT_SPEED: f32 = 1.0;
    pub const MIN_SPEED: f32 = 0.5;
    pub const MAX_SPEED: f32 = 2.0;
    pub const BASE_FREQ_HZ: f32 = 220.0;
    pub const VOICE_FREQ_STEP_HZ: f32 = 11.0;
    pub const VOICE_FREQ_SPAN_HZ: f32 = 88.0;
    pub const CHUNK_FREQ_STEP_HZ: f32 = 14.0;
    pub const MS_PER_PHONEME: u32 = 22;
    pub const MIN_CHUNK_MS: u32 = 100;
    pub const MAX_CHUNK_MS: u32 = 1800;
    pub const SYNTH_AMPLITUDE: f32 = 0.24;
    pub const FIRST_CHUNK_LATENCY_MS: u32 = 145;

    pub const VOICE_EN: &str = "af_heart";
    pub const VOICE_ES: &str = "ef_dora";
    pub const VOICE_FR: &str = "ff_siwis";
    pub const VOICE_HI: &str = "hf_alpha";
    pub const VOICE_IT: &str = "if_sara";
    pub const VOICE_JA: &str = "jf_alpha";
    pub const VOICE_PT: &str = "pf_dora";
    pub const VOICE_ZH: &str = "zf_xiaobei";
}

pub mod ble {
    pub const GATT_SERVICE_UUID: &str = "6e400001-b5a3-f393-e0a9-e50e24dcca9e";
    pub const GATT_TX_CHAR_UUID: &str = "6e400002-b5a3-f393-e0a9-e50e24dcca9e";
    pub const GATT_RX_CHAR_UUID: &str = "6e400003-b5a3-f393-e0a9-e50e24dcca9e";
    pub const DEFAULT_MTU_BYTES: u16 = 247;
    pub const RELAY_OVERHEAD_MS: u32 = 38;
}

pub mod metrics {
    pub const VAD_MS: u32 = 7;
    pub const THERMAL_SERIOUS_STT_PENALTY_MS: u32 = 55;
    pub const THERMAL_CRITICAL_STT_PENALTY_MS: u32 = 110;
    pub const THERMAL_SERIOUS_TTS_PENALTY_MS: u32 = 30;
    pub const THERMAL_CRITICAL_TTS_PENALTY_MS: u32 = 65;
    pub const TAIL_STREAM_OVERHEAD_MS: u32 = 160;
}
