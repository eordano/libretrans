pub mod agc {
    pub const TARGET_RMS: f32 = 0.14;
    pub const PEAK_CEILING: f32 = 0.92;
    pub const MIN_SPEECH_RMS: f32 = 0.0004;
    pub const MAX_GAIN: f32 = 36.0;
    pub const MIN_GAIN: f32 = 0.5;
}

pub mod casing {
    pub const UPPERCASE_RATIO_THRESHOLD: f32 = 0.85;
}

pub mod alignment {
    pub const BASE_WORD_WEIGHT: f64 = 1.6;
    pub const CHAR_WEIGHT: f64 = 0.55;
    pub const SOFT_PUNCT_PAUSE_WEIGHT: f64 = 1.4;
    pub const STRONG_PUNCT_PAUSE_WEIGHT: f64 = 2.6;
    pub const DEFAULT_SAMPLE_RATE: u32 = 24_000;
}

pub mod jni_slots {
    pub const EXCEPTION_CLEAR: usize = 17;
    pub const DELETE_LOCAL_REF: usize = 23;
    pub const GET_OBJECT_CLASS: usize = 31;
    pub const GET_METHOD_ID: usize = 33;
    pub const CALL_BOOLEAN_METHOD_A: usize = 39;
    pub const CALL_VOID_METHOD_A: usize = 63;
    pub const NEW_STRING: usize = 163;
    pub const GET_STRING_LENGTH: usize = 164;
    pub const GET_STRING_CHARS: usize = 165;
    pub const RELEASE_STRING_CHARS: usize = 166;
    pub const GET_STRING_UTF_CHARS: usize = 169;
    pub const RELEASE_STRING_UTF_CHARS: usize = 170;
    pub const GET_ARRAY_LENGTH: usize = 171;
    pub const NEW_FLOAT_ARRAY: usize = 181;
    pub const GET_FLOAT_ARRAY_REGION: usize = 205;
    pub const SET_FLOAT_ARRAY_REGION: usize = 213;
    pub const EXCEPTION_CHECK: usize = 228;
}
