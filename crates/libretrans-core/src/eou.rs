use crate::defaults;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Eagerness {
    Low,
    Medium,
    High,
    Auto,
}

impl Eagerness {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "low" => Some(Self::Low),
            "medium" | "med" => Some(Self::Medium),
            "high" => Some(Self::High),
            "auto" => Some(Self::Auto),
            _ => None,
        }
    }

    pub fn triple(self) -> (f32, u32, u32) {
        match self {
            Self::Low => defaults::eou::eagerness::LOW,
            Self::Medium | Self::Auto => defaults::eou::eagerness::MEDIUM,
            Self::High => defaults::eou::eagerness::HIGH,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EouKind {
    Vad,
    Text,
    Audio,
    Fusion,
    Heuristic,
    Integrated,
}

impl EouKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Vad => "vad",
            Self::Text => "text",
            Self::Audio => "audio",
            Self::Fusion => "fusion",
            Self::Heuristic => "heuristic",
            Self::Integrated => "integrated",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "vad" => Some(Self::Vad),
            "text" => Some(Self::Text),
            "audio" => Some(Self::Audio),
            "fusion" => Some(Self::Fusion),
            "heuristic" => Some(Self::Heuristic),
            "integrated" => Some(Self::Integrated),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioPadAlignment {
    Leading,
    Trailing,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FusionRule {
    NoisyOr,
    Max,
    Mean,
    Weighted,
    Gated,
}

impl FusionRule {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "noisy_or" => Some(Self::NoisyOr),
            "max" => Some(Self::Max),
            "mean" => Some(Self::Mean),
            "weighted" => Some(Self::Weighted),
            "gated" => Some(Self::Gated),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct GatedFusionFeatures {
    pub p_text: f32,
    pub p_audio: f32,
    pub audio_ms: u32,
    pub partial_chars: usize,
    pub strong_terminator: bool,
    pub soft_terminator: bool,
    pub continuation_word: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct GatedFusionWeights {
    pub bias: f32,
    pub w_p_text: f32,
    pub w_p_audio: f32,
    pub w_log_audio_s: f32,
    pub w_log_chars: f32,
    pub w_strong_term: f32,
    pub w_soft_term: f32,
    pub w_continuation: f32,
}

pub const DEFAULT_GATED_FUSION_WEIGHTS: GatedFusionWeights = GatedFusionWeights {
    bias: 0.45,
    w_p_text: -0.60,
    w_p_audio: 1.35,
    w_log_audio_s: 0.25,
    w_log_chars: -0.10,
    w_strong_term: -0.35,
    w_soft_term: 0.15,
    w_continuation: 0.40,
};

pub trait EouModel: Send + Sync {
    fn score(&self, context: &str) -> f32;

    fn score_with_audio(&self, context: &str, _audio: &[f32], _sample_rate: u32) -> f32 {
        self.score(context)
    }
}

#[derive(Clone, Debug)]
pub struct EouConfig {
    pub kind: EouKind,
    pub p_threshold: f32,
    pub min_delay_ms: u32,
    pub max_delay_ms: u32,
    pub silence_hard_cap_ms: u32,
    pub inference_timeout_ms: u32,
    pub fusion_rule: FusionRule,
    pub fusion_weight_text: f32,
    pub min_speech_for_response_ms: u64,
    pub audio_pad_alignment: AudioPadAlignment,
}

impl Default for EouConfig {
    fn default() -> Self {
        Self {
            kind: EouKind::Fusion,
            p_threshold: defaults::eou::P_THRESHOLD,
            min_delay_ms: defaults::eou::MIN_DELAY_MS,
            max_delay_ms: defaults::eou::MAX_DELAY_MS,
            silence_hard_cap_ms: defaults::eou::SILENCE_HARD_CAP_MS,
            inference_timeout_ms: defaults::eou::INFERENCE_TIMEOUT_MS,
            fusion_rule: FusionRule::Gated,
            fusion_weight_text: defaults::eou::FUSION_WEIGHT_TEXT,
            min_speech_for_response_ms: defaults::eou::MIN_SPEECH_FOR_RESPONSE_MS,
            audio_pad_alignment: AudioPadAlignment::Leading,
        }
    }
}

pub fn is_garbage_prob(p: f32) -> bool {
    !p.is_finite() || !(0.0..=1.0).contains(&p)
}

pub fn extract_gated_fusion_features(
    p_text: f32,
    p_audio: f32,
    transcript: &str,
    audio_ms: u32,
) -> GatedFusionFeatures {
    let trimmed = transcript.trim();
    let last_char = trimmed.chars().last();
    let strong_terminator = matches!(last_char, Some('.' | '!' | '?' | '。' | '！' | '？'));
    let soft_terminator = matches!(last_char, Some(',' | ';' | ':' | '、' | '，'));
    let last_word = trimmed
        .split_whitespace()
        .last()
        .unwrap_or("")
        .trim_matches(|c: char| !c.is_alphanumeric())
        .to_ascii_lowercase();
    let continuation_word = matches!(
        last_word.as_str(),
        "and" | "but" | "or" | "so" | "the" | "to" | "of" | "um" | "uh" | "because" | "that"
    );
    GatedFusionFeatures {
        p_text,
        p_audio,
        audio_ms,
        partial_chars: trimmed.chars().count(),
        strong_terminator,
        soft_terminator,
        continuation_word,
    }
}

pub fn combine_fusion_gated(features: GatedFusionFeatures, w: GatedFusionWeights) -> f32 {
    let z = w.bias
        + w.w_p_text * features.p_text
        + w.w_p_audio * features.p_audio
        + w.w_log_audio_s * (1.0 + features.audio_ms as f32 / 1000.0).ln()
        + w.w_log_chars * (1.0 + features.partial_chars as f32).ln()
        + w.w_strong_term * if features.strong_terminator { 1.0 } else { 0.0 }
        + w.w_soft_term * if features.soft_terminator { 1.0 } else { 0.0 }
        + w.w_continuation * if features.continuation_word { 1.0 } else { 0.0 };
    let gate = 1.0 / (1.0 + (-z).exp());
    (gate * features.p_audio + (1.0 - gate) * features.p_text).clamp(0.0, 1.0)
}

pub fn combine_fusion(
    rule: FusionRule,
    p_text: f32,
    p_audio: f32,
    weight_text: f32,
    transcript: &str,
    audio_ms: u32,
) -> f32 {
    let t_bad = is_garbage_prob(p_text);
    let a_bad = is_garbage_prob(p_audio);
    match (t_bad, a_bad) {
        (true, true) => return defaults::eou::FAILURE_P_DEFAULT,
        (true, false) => return p_audio,
        (false, true) => return p_text,
        (false, false) => {}
    }
    match rule {
        FusionRule::NoisyOr => (1.0 - (1.0 - p_text) * (1.0 - p_audio)).clamp(0.0, 1.0),
        FusionRule::Max => p_text.max(p_audio),
        FusionRule::Mean => 0.5 * (p_text + p_audio),
        FusionRule::Weighted => {
            let w = if weight_text.is_finite() {
                weight_text.clamp(0.0, 1.0)
            } else {
                0.5
            };
            (w * p_text + (1.0 - w) * p_audio).clamp(0.0, 1.0)
        }
        FusionRule::Gated => {
            let feats = extract_gated_fusion_features(p_text, p_audio, transcript, audio_ms);
            combine_fusion_gated(feats, DEFAULT_GATED_FUSION_WEIGHTS)
        }
    }
}

pub fn sigmoid_lerp(
    p: f32,
    p_threshold: f32,
    p_max: f32,
    max_delay_ms: u64,
    min_delay_ms: u64,
) -> u64 {
    if !p.is_finite() || !p_threshold.is_finite() || !p_max.is_finite() || p <= p_threshold {
        return max_delay_ms;
    }
    if p >= p_max {
        return min_delay_ms;
    }
    let span = (p_max - p_threshold).max(f32::EPSILON);
    let x = (p - p_threshold) / span;
    let k = defaults::eou::CURVE_K;
    let z = k * (x - 0.5);
    let s = 1.0 / (1.0 + (-z).exp());
    let s0 = 1.0 / (1.0 + (k * 0.5_f32).exp());
    let s1 = 1.0 / (1.0 + (-k * 0.5_f32).exp());
    let t = ((s - s0) / (s1 - s0)).clamp(0.0, 1.0);
    let delay = max_delay_ms as f32 + (min_delay_ms as f32 - max_delay_ms as f32) * t;
    delay.round().max(0.0) as u64
}
