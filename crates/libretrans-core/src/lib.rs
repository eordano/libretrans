pub mod aec;
pub mod audio;
pub mod chunker;
pub mod defaults;
pub mod eou;
pub mod lid;
pub mod pipeline;
pub mod runtime;
pub mod spatial;
pub mod state;
pub mod streaming_diar;
pub mod types;
pub mod watermark;

pub use aec::{AecMetrics, SpeakerEchoCanceller};
pub use audio::{BluetoothAudioProfile, BluetoothRoutingPolicy};
pub use chunker::{ClauseChunker, PrefixStabilizer};
pub use eou::{
    combine_fusion, combine_fusion_gated, extract_gated_fusion_features, is_garbage_prob,
    sigmoid_lerp, AudioPadAlignment, Eagerness, EouConfig, EouKind, EouModel, FusionRule,
    GatedFusionFeatures, GatedFusionWeights, DEFAULT_GATED_FUSION_WEIGHTS,
};
pub use lid::{FastTextLid, LidPrediction};
pub use pipeline::{
    AcceleratorTarget, PipelineError, PipelineMetrics, QuantizationProfile, StackCapabilities,
    StackKind, StackStageSummary, ThermalStatus, TranslationRequest, TranslationStack,
    TurnOutput, VadEvent,
};
pub use spatial::{
    band_limited_gcc_phat_doa_48k, estimate_f0_hz, seat_label_for_azimuth, BinauralHrtfPanner,
    DoaEstimate, PriorityPolicy, SpeakerAssignment, SpeakerEntry, SpeakerRegistry, SpatialMixer,
    TrackPlaybackSnapshot, MAX_SPATIAL_TRACKS, MIXER_BLOCK_FRAMES, MIXER_SAMPLE_RATE,
};
pub use state::{
    InvariantViolation, MultiTrackSessionState, RespPhase, SessionPhase, SessionState,
    TrackSession, VadPhase,
};
pub use types::{
    DurationMs, Epoch, EventId, ItemId, LangCode, Millis, MonoF32At16k, MonoF32At24k,
    MonoF32At48k, ResponseId, SessionId, StereoS16At48k,
};
pub use watermark::{
    detect_postmix_channel, PostMixWatermarker, ProvenancePayload, WatermarkDetection,
};
