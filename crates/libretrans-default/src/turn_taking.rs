use libretrans_core::audio::rms_energy;
use libretrans_core::eou::{combine_fusion, sigmoid_lerp, EouConfig, EouKind};
use libretrans_core::types::DurationMs;

#[derive(Clone, Debug)]
pub struct TurnVerdict {
    pub probability: f32,
    pub delay_ms: DurationMs,
    pub suppress_backchannel: bool,
}

pub struct TurnTakingGate {
    cfg: EouConfig,
}

impl TurnTakingGate {
    pub fn new(cfg: EouConfig) -> Self {
        Self { cfg }
    }

    pub fn config(&self) -> &EouConfig {
        &self.cfg
    }

    pub fn evaluate(&self, transcript: &str, audio_16k: &[f32]) -> TurnVerdict {
        let audio_ms = (audio_16k.len() as u64) * 1000 / 16_000;
        let suppress_backchannel = audio_ms < self.cfg.min_speech_for_response_ms;

        let p_text = score_text_head(transcript);
        let p_audio = score_audio_head(audio_16k);
        let p = match self.cfg.kind {
            EouKind::Vad => 1.0,
            EouKind::Text | EouKind::Heuristic => p_text,
            EouKind::Audio => p_audio,
            EouKind::Fusion | EouKind::Integrated => combine_fusion(
                self.cfg.fusion_rule,
                p_text,
                p_audio,
                self.cfg.fusion_weight_text,
                transcript,
                audio_ms as u32,
            ),
        };
        let raw_delay = sigmoid_lerp(
            p,
            self.cfg.p_threshold,
            1.0,
            self.cfg.max_delay_ms as u64,
            self.cfg.min_delay_ms as u64,
        );
        let capped = raw_delay.min(self.cfg.silence_hard_cap_ms as u64);
        TurnVerdict {
            probability: p,
            delay_ms: DurationMs(capped),
            suppress_backchannel,
        }
    }
}

fn score_text_head(transcript: &str) -> f32 {
    let trimmed = transcript.trim();
    if trimmed.is_empty() {
        return 0.50;
    }
    match trimmed.chars().last() {
        Some('.' | '!' | '?' | '。' | '！' | '？') => 0.95,
        Some(',' | ';' | ':' | '，' | '；') => 0.65,
        _ => {
            let last = trimmed
                .split_whitespace()
                .last()
                .unwrap_or("")
                .to_ascii_lowercase();
            match last.as_str() {
                "um" | "uh" | "er" => 0.10,
                "and" | "but" | "or" | "so" | "the" | "to" | "because" => 0.25,
                _ => 0.72,
            }
        }
    }
}

fn score_audio_head(audio_16k: &[f32]) -> f32 {
    if audio_16k.len() < 3200 {
        return 0.50;
    }
    let tail_len = (audio_16k.len() / 5).max(1600).min(audio_16k.len());
    let body_rms = rms_energy(&audio_16k[..audio_16k.len() - tail_len]);
    let tail_rms = rms_energy(&audio_16k[audio_16k.len() - tail_len..]);
    if body_rms < 1e-4 {
        return 0.50;
    }
    let ratio = (tail_rms / body_rms).clamp(0.0, 2.0);
    (1.0 - 0.45 * ratio).clamp(0.15, 0.96)
}
