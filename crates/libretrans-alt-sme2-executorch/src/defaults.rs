pub mod env {
    pub const ISA_OVERRIDE: &str = "LIBRETRANS_SME2_ISA";
    pub const ARENA_BYTES: &str = "LIBRETRANS_EXECUTORCH_ARENA_BYTES";
    pub const PTE_PROGRAM_DIR: &str = "LIBRETRANS_EXECUTORCH_PTE_DIR";
    pub const ENABLE_QNN_DELEGATION: &str = "LIBRETRANS_EXECUTORCH_QNN_DELEGATE";
}

pub mod capabilities {
    pub const ESTIMATED_RAM_MB: u32 = 1480;
    pub const ESTIMATED_FIRST_AUDIO_MS: u32 = 740;
    pub const ESTIMATED_POWER_WATTS: f32 = 1.25;

    pub const STAGE_VAD: &str = "Silero / energy hybrid VAD (zero-copy ring buffer)";
    pub const STAGE_STT: &str = "Streaming Moonshine / Whisper ExecuTorch .pte (KleidiAI SME2 QC8W)";
    pub const STAGE_TURN_TAKING: &str = "Audio+Text EOU fusion + instant barge-in";
    pub const STAGE_TRANSLATION: &str = "Compact Llama / NLLB ExecuTorch .pte (static PlannedArena)";
    pub const STAGE_TTS: &str = "VITS / MMS / TinyVoca 24kHz (audio-locked WordAudioSpan)";
}

pub mod isa {
    pub const SME2_THROUGHPUT_SCALE: f32 = 6.0;
    pub const SVE2_THROUGHPUT_SCALE: f32 = 3.2;
    pub const NEON_DOTPROD_THROUGHPUT_SCALE: f32 = 2.0;
    pub const PORTABLE_SCALAR_THROUGHPUT_SCALE: f32 = 1.0;

    pub const SME2_TILE_WIDTH_BYTES: usize = 64;
    pub const SVE2_TILE_WIDTH_BYTES: usize = 32;
    pub const NEON_TILE_WIDTH_BYTES: usize = 16;
    pub const SCALAR_TILE_WIDTH_BYTES: usize = 4;

    pub const NOMINAL_THREADS: usize = 4;
    pub const FAIR_THREADS: usize = 4;
    pub const SERIOUS_THREADS: usize = 2;
    pub const CRITICAL_THREADS: usize = 1;

    pub const SERIOUS_TILE_DIVISOR: usize = 2;
    pub const CRITICAL_TILE_DIVISOR: usize = 4;
    pub const MIN_TILE_WIDTH_BYTES: usize = 4;

    pub const THERMAL_NOMINAL_PENALTY_PCT: u32 = 0;
    pub const THERMAL_FAIR_PENALTY_PCT: u32 = 10;
    pub const THERMAL_SERIOUS_PENALTY_PCT: u32 = 35;
    pub const THERMAL_CRITICAL_PENALTY_PCT: u32 = 75;

    pub const INT4_SIGN_OFFSET: i32 = 8;
}

pub mod arena {
    pub const ALIGNMENT_BYTES: usize = 64;
    pub const MAX_PLANNED_SLOTS: usize = 16;

    pub const DEFAULT_ARENA_BYTES: usize = 8 * 1024 * 1024;
    pub const ENCODER_SCRATCH_BYTES: usize = 2 * 1024 * 1024;
    pub const DECODER_SCRATCH_BYTES: usize = 3 * 1024 * 1024;
    pub const VOCODER_SCRATCH_BYTES: usize = 1024 * 1024;
    pub const KV_CACHE_SCRATCH_BYTES: usize = 1024 * 1024;

    pub const ENCODER_WEIGHTS_MB: u32 = 320;
    pub const DECODER_WEIGHTS_MB: u32 = 760;
    pub const VOCODER_WEIGHTS_MB: u32 = 180;
    pub const KV_CACHE_WEIGHTS_MB: u32 = 220;
}

pub mod program {
    pub const DEFAULT_PTE_DIR: &str = "models/executorch-sme2";
    pub const ENCODER_PTE_FILE: &str = "moonshine_encoder_qc8w.pte";
    pub const DECODER_PTE_FILE: &str = "nllb_llama_decoder_int4.pte";
    pub const VOCODER_PTE_FILE: &str = "vits_tinyvoca_24k.pte";
    pub const KV_CACHE_PTE_FILE: &str = "kv_cache_planned.pte";
    pub const PTE_MAGIC: [u8; 4] = *b"ET01";
}

pub mod vad {
    pub const RING_CAPACITY_SAMPLES: usize = 16_000 * 4;
    pub const ENERGY_GAIN: f32 = 6.0;
    pub const SMOOTHING_ALPHA: f32 = 0.7;
    pub const SILENCE_FLOOR_RMS: f32 = 0.004;
}

pub mod stt {
    pub const STREAM_CHUNK_SAMPLES: usize = 16_000 * 400 / 1000;
    pub const FEATURE_PROJECTION_LEN: usize = 64;
    pub const QUANT_SCALE: f32 = 1.0 / 127.0;
}

pub mod eou {
    pub const TEXT_STRONG_TERMINATOR_P: f32 = 0.95;
    pub const TEXT_SOFT_TERMINATOR_P: f32 = 0.65;
    pub const TEXT_FILLER_P: f32 = 0.10;
    pub const TEXT_CONTINUATION_P: f32 = 0.25;
    pub const TEXT_NEUTRAL_P: f32 = 0.74;
    pub const TEXT_EMPTY_P: f32 = 0.50;

    pub const AUDIO_MIN_SAMPLES: usize = 3200;
    pub const AUDIO_TAIL_MIN_SAMPLES: usize = 1600;
    pub const AUDIO_TAIL_FRACTION_DIV: usize = 5;
    pub const AUDIO_BODY_RMS_FLOOR: f32 = 1e-4;
    pub const AUDIO_DECAY_SLOPE: f32 = 0.45;
    pub const AUDIO_P_MIN: f32 = 0.15;
    pub const AUDIO_P_MAX: f32 = 0.96;
}

pub mod vits {
    pub const SAMPLE_RATE: u32 = 24_000;
    pub const SAMPLES_PER_MS: usize = 24;
    pub const BASE_WORD_MS: u64 = 120;
    pub const CHAR_DURATION_MS: u64 = 38;
    pub const MAX_WORD_MS: u64 = 680;
    pub const INTER_WORD_PAUSE_MS: u64 = 35;
    pub const SENTENCE_PAUSE_MS: u64 = 110;
    pub const BASE_FREQ_HZ: f32 = 210.0;
    pub const FREQ_STEP_HZ: f32 = 14.0;
    pub const FREQ_MOD_BUCKETS: usize = 12;
    pub const VOICE_FREQ_STEP_HZ: f32 = 9.0;
    pub const VOICE_MOD_BUCKETS: usize = 7;
    pub const AMPLITUDE: f32 = 0.35;
    pub const FADE_SAMPLES: usize = 96;
}

pub mod latency {
    pub const VAD_BASE_MS: u32 = 6;
    pub const STT_SME2_MS: u32 = 180;
    pub const EOU_BASE_MS: u32 = 24;
    pub const TRANSLATION_SME2_MS: u32 = 290;
    pub const TTS_FIRST_CHUNK_SME2_MS: u32 = 240;
    pub const TTS_TAIL_SME2_MS: u32 = 160;
    pub const QNN_DELEGATION_SPEEDUP_PCT: u32 = 15;
}
