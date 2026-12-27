pub const STACK_ID: &str = "alt-litert-gemma";
pub const OPT_IN_ENV: &str = libretrans_core::defaults::env::ENABLE_ALT_LITERT_GEMMA;

pub mod env {
    pub const LITERT_BACKEND: &str = "LIBRETRANS_LITERT_BACKEND";
    pub const DIMENSITY_TIER: &str = "LIBRETRANS_DIMENSITY_TIER";
    pub const AOT_CACHE_DIR: &str = "LIBRETRANS_LITERT_AOT_CACHE_DIR";
    pub const VOICE_CLONE: &str = "LIBRETRANS_LITERT_VOICE_CLONE";
}

pub mod capabilities {
    pub const ENABLED_BY_DEFAULT: bool = false;
    pub const STREAMING_STT: bool = true;
    pub const UNIFIED_SPEECH_TO_SPEECH: bool = false;
    pub const SUPPORTS_VOICE_CLONING: bool = true;
    pub const SUPPORTS_BARGE_IN: bool = true;
    pub const ESTIMATED_RAM_MB: u32 = 2450;
    pub const ESTIMATED_FIRST_AUDIO_MS: u32 = 890;
    pub const ESTIMATED_POWER_WATTS: f32 = 1.5;

    pub const STAGE_VAD: &str = "Local lightweight energy+ZCR VAD with AEC gate";
    pub const STAGE_STT: &str =
        "SenseVoice-Small / Moonshine via LiteRT CompiledModel AOT (AHardwareBuffer)";
    pub const STAGE_TURN_TAKING: &str = "Gated Fusion EOU (combine_fusion + sigmoid_lerp)";
    pub const STAGE_TRANSLATION: &str =
        "Google TranslateGemma 4B via LiteRT-LM (MediaTek NeuroPilot AOT)";
    pub const STAGE_TTS: &str = "Local neural TTS with timbre voice-cloning profile";
}

pub mod litert {
    pub const DEFAULT_AOT_CACHE_DIR: &str = "/data/local/tmp/libretrans/litert_aot";
    pub const ASR_MODEL_ID: &str = "iic/SenseVoiceSmall-litert-int8";
    pub const MOONSHINE_MODEL_ID: &str = "usefulsensors/moonshine-base-litert-int8";
    pub const TRANSLATE_MODEL_ID: &str = "google/translategemma-4b-it-litert-int4";
    pub const AHWB_FORMAT_BLOB: &str = "AHARDWAREBUFFER_FORMAT_BLOB";
    pub const AHWB_USAGE_CPU_WRITE_OFTEN: u64 = 0x0000_0030;
    pub const AHWB_USAGE_GPU_DATA_BUFFER: u64 = 0x0100_0000;
    pub const AHWB_USAGE_NPU_ZERO_COPY: u64 =
        AHWB_USAGE_CPU_WRITE_OFTEN | AHWB_USAGE_GPU_DATA_BUFFER;
    pub const ASR_INPUT_BYTES: usize = 512 * 1024;
    pub const ASR_OUTPUT_BYTES: usize = 64 * 1024;
    pub const LLM_INPUT_BYTES: usize = 2 * 1024 * 1024;
    pub const LLM_OUTPUT_BYTES: usize = 512 * 1024;
    pub const AOT_HANDLE_SEED: u64 = 0x4148_5742_0000_0001;
    pub const FORBIDDEN_DELEGATES: [&str; 4] = [
        "nnapi",
        "android_nnapi",
        "nnapi_delegate",
        "android-nnapi",
    ];

    pub const D8300_SOC: &str = "mt6897";
    pub const D8300_NPU: &str = "APU 780";
    pub const D8300_TOPS: f32 = 34.0;
    pub const D8300_LATENCY_SCALE: f32 = 1.20;

    pub const D9300_SOC: &str = "mt6989";
    pub const D9300_NPU: &str = "APU 790";
    pub const D9300_TOPS: f32 = 48.0;
    pub const D9300_LATENCY_SCALE: f32 = 1.00;

    pub const D9400_SOC: &str = "mt6991";
    pub const D9400_NPU: &str = "APU 890";
    pub const D9400_TOPS: f32 = 64.0;
    pub const D9400_LATENCY_SCALE: f32 = 0.85;
}

pub mod vad_aec {
    pub const FRAME_SAMPLES: usize = 320;
    pub const ENERGY_THRESHOLD: f32 = 0.015;
    pub const ZCR_MIN: f32 = 0.004;
    pub const ZCR_MAX: f32 = 0.45;
    pub const AEC_ECHO_ATTENUATION: f32 = 0.25;
    pub const AEC_NOISE_FLOOR: f32 = 0.004;
    pub const HANGOVER_FRAMES: usize = 4;
}

pub mod sensevoice {
    pub const CHUNK_SAMPLES: usize = 12_800;
    pub const STRIDE_SAMPLES: usize = 6_400;
    pub const TAG_OPEN: &str = "<|";
    pub const TAG_CLOSE: &str = "|>";
    pub const DEFAULT_FALLBACK_TRANSCRIPT: &str =
        "<|en|><|NEUTRAL|><|Speech|><|woitn|>Speech captured on device.";
    pub const EMOTION_TAGS: [&str; 7] = [
        "NEUTRAL",
        "HAPPY",
        "SAD",
        "ANGRY",
        "FEARFUL",
        "DISGUSTED",
        "SURPRISED",
    ];
    pub const EVENT_TAGS: [&str; 6] = [
        "Speech",
        "BGM",
        "Applause",
        "Laughter",
        "Crying",
        "Sneeze",
    ];
}

pub mod eou {
    pub const MIN_AUDIO_SAMPLES: usize = 3200;
    pub const DEFAULT_PROB: f32 = 0.50;
    pub const STRONG_TERM_PROB: f32 = 0.94;
    pub const SOFT_TERM_PROB: f32 = 0.62;
    pub const FILLER_PROB: f32 = 0.12;
    pub const CONTINUATION_PROB: f32 = 0.28;
    pub const NORMAL_WORD_PROB: f32 = 0.74;
    pub const AUDIO_TAIL_FRACTION_DIV: usize = 5;
    pub const AUDIO_TAIL_MIN_SAMPLES: usize = 1600;
    pub const AUDIO_SILENCE_EPS: f32 = 1e-4;
    pub const AUDIO_RATIO_CLAMP_MAX: f32 = 2.0;
    pub const AUDIO_DECAY_SLOPE: f32 = 0.44;
    pub const AUDIO_PROB_MIN: f32 = 0.15;
    pub const AUDIO_PROB_MAX: f32 = 0.96;
}

pub mod translategemma {
    pub const LANGUAGE_COUNT: usize = 55;
    pub const BOS_TOKEN: &str = "<bos>";
    pub const START_OF_TURN: &str = "<start_of_turn>";
    pub const END_OF_TURN: &str = "<end_of_turn>";
    pub const SERIOUS_CLAUSE_WORDS: usize = 4;
    pub const CRITICAL_CLAUSE_WORDS: usize = 3;
    pub const MAX_CRITICAL_CHARS: usize = 240;

    pub const SUPPORTED_LANGUAGES: [(&str, &str); LANGUAGE_COUNT] = [
        ("en", "English"),
        ("es", "Spanish"),
        ("fr", "French"),
        ("de", "German"),
        ("it", "Italian"),
        ("pt", "Portuguese"),
        ("nl", "Dutch"),
        ("ru", "Russian"),
        ("uk", "Ukrainian"),
        ("pl", "Polish"),
        ("cs", "Czech"),
        ("sk", "Slovak"),
        ("ro", "Romanian"),
        ("hu", "Hungarian"),
        ("bg", "Bulgarian"),
        ("hr", "Croatian"),
        ("sr", "Serbian"),
        ("sl", "Slovenian"),
        ("el", "Greek"),
        ("tr", "Turkish"),
        ("ar", "Arabic"),
        ("he", "Hebrew"),
        ("fa", "Persian"),
        ("hi", "Hindi"),
        ("bn", "Bengali"),
        ("ur", "Urdu"),
        ("ta", "Tamil"),
        ("te", "Telugu"),
        ("mr", "Marathi"),
        ("gu", "Gujarati"),
        ("kn", "Kannada"),
        ("ml", "Malayalam"),
        ("pa", "Punjabi"),
        ("zh", "Chinese"),
        ("ja", "Japanese"),
        ("ko", "Korean"),
        ("vi", "Vietnamese"),
        ("th", "Thai"),
        ("id", "Indonesian"),
        ("ms", "Malay"),
        ("tl", "Tagalog"),
        ("sw", "Swahili"),
        ("af", "Afrikaans"),
        ("da", "Danish"),
        ("sv", "Swedish"),
        ("no", "Norwegian"),
        ("fi", "Finnish"),
        ("et", "Estonian"),
        ("lv", "Latvian"),
        ("lt", "Lithuanian"),
        ("ca", "Catalan"),
        ("gl", "Galician"),
        ("eu", "Basque"),
        ("ga", "Irish"),
        ("cy", "Welsh"),
    ];
}

pub mod voice_clone {
    pub const DEFAULT_VOICE_CLONE_ENABLED: bool = true;
    pub const DEFAULT_VOICE_NAME: &str = "litert_neutral";
    pub const MIN_ENROLL_MS: u64 = 500;
    pub const MIN_PEAK_AMPLITUDE: f32 = 0.01;
    pub const PITCH_MIN_HZ: f32 = 75.0;
    pub const PITCH_MAX_HZ: f32 = 420.0;
    pub const PITCH_PEAK_RATIO: f32 = 0.85;
    pub const DEFAULT_PITCH_HZ: f32 = 185.0;
    pub const CENTROID_MIN_HZ: f32 = 150.0;
    pub const CENTROID_MAX_HZ: f32 = 5500.0;
    pub const EMBEDDING_DIM: usize = 8;
    pub const BAND_CENTERS_HZ: [f32; EMBEDDING_DIM] = [
        160.0, 320.0, 640.0, 1100.0, 1800.0, 2800.0, 4200.0, 6000.0,
    ];
    pub const ANALYSIS_WINDOW_SAMPLES: usize = 4096;
    pub const BASE_SYNTH_AMPLITUDE: f32 = 0.28;
    pub const MS_PER_WORD: u32 = 135;
    pub const MIN_CLAUSE_MS: u32 = 120;
    pub const MAX_CLAUSE_MS: u32 = 1100;
    pub const HARMONIC_2_GAIN: f32 = 0.35;
    pub const HARMONIC_3_GAIN: f32 = 0.18;
    pub const CLAUSE_PITCH_STEP_HZ: f32 = 9.0;
    pub const DEFAULT_BRIGHTNESS: f32 = 0.35;
}

pub mod bluetooth {
    pub const A2DP_ADDED_LATENCY_MS: u32 = 45;
    pub const LC3_ISO_ADDED_LATENCY_MS: u32 = 18;
    pub const BLE_RELAY_ADDED_LATENCY_MS: u32 = 32;
    pub const SCO_ADDED_LATENCY_MS: u32 = 65;
    pub const DUCKING_ATTENUATION_DB: f32 = -12.0;
    pub const NO_DUCKING_DB: f32 = 0.0;

    pub const CAPTURE_PHONE_MIC: &str = "phone_beamforming_mic_16k";
    pub const CAPTURE_LC3_CIS: &str = "le_audio_lc3_bidirectional_cis";
    pub const CAPTURE_DUAL_PHONE_LOCAL: &str = "local_phone_mic_with_nearby_ble_sync";
    pub const CAPTURE_SCO_HFP: &str = "classic_hfp_sco_mic";

    pub const PLAYBACK_A2DP: &str = "a2dp_wideband_48k";
    pub const PLAYBACK_LC3_ISO: &str = "le_audio_lc3_isochronous_48k";
    pub const PLAYBACK_BLE_RELAY: &str = "nearby_dual_phone_ble_relay";
    pub const PLAYBACK_SCO: &str = "classic_hfp_sco_8k_16k";

    pub const CODEC_A2DP: &str = "AAC/SBC-A2DP";
    pub const CODEC_LC3_ISO: &str = "LC3-ISO";
    pub const CODEC_BLE_RELAY: &str = "Nearby-BLE-LC3";
    pub const CODEC_SCO: &str = "mSBC/CVSD-SCO";
}

pub mod metrics {
    pub const BASE_VAD_MS: u32 = 6;
    pub const BASE_STT_MS: u32 = 165;
    pub const BASE_EOU_MS: u32 = 28;
    pub const BASE_TRANSLATION_MS: u32 = 260;
    pub const BASE_TTS_FIRST_CHUNK_MS: u32 = 160;
    pub const THERMAL_SERIOUS_PENALTY_MS: u32 = 140;
    pub const THERMAL_CRITICAL_PENALTY_MS: u32 = 290;
    pub const VOICE_CLONE_OVERHEAD_MS: u32 = 22;
}
