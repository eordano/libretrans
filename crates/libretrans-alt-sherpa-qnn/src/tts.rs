use std::sync::atomic::{AtomicBool, Ordering};

use libretrans_core::audio::synth_tone_24k;
use libretrans_core::types::MonoF32At24k;

use crate::defaults::{models as model_defaults, tts as tts_defaults};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SherpaTtsEngine {
    VitsPiper,
    MatchaTts,
}

impl Default for SherpaTtsEngine {
    fn default() -> Self {
        Self::VitsPiper
    }
}

impl SherpaTtsEngine {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::VitsPiper => tts_defaults::VITS_PIPER_ID,
            Self::MatchaTts => tts_defaults::MATCHA_ID,
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "vits" | "piper" | "vits-piper" => Some(Self::VitsPiper),
            "matcha" | "matcha-tts" => Some(Self::MatchaTts),
            _ => None,
        }
    }

    pub fn model_stem(self) -> &'static str {
        match self {
            Self::VitsPiper => model_defaults::VITS_PIPER_STEM,
            Self::MatchaTts => model_defaults::MATCHA_TTS_STEM,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SherpaTtsConfig {
    pub engine: SherpaTtsEngine,
    pub default_voice: String,
    pub sample_rate: u32,
}

impl Default for SherpaTtsConfig {
    fn default() -> Self {
        Self {
            engine: SherpaTtsEngine::default(),
            default_voice: tts_defaults::DEFAULT_VOICE.to_string(),
            sample_rate: MonoF32At24k::SAMPLE_RATE,
        }
    }
}

pub struct SherpaClauseTts {
    cfg: SherpaTtsConfig,
    cancelled: AtomicBool,
}

impl SherpaClauseTts {
    pub fn new(cfg: SherpaTtsConfig) -> Self {
        Self {
            cfg,
            cancelled: AtomicBool::new(false),
        }
    }

    pub fn config(&self) -> &SherpaTtsConfig {
        &self.cfg
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    pub fn reset(&self) {
        self.cancelled.store(false, Ordering::Release);
    }

    pub fn synthesize_clause(
        &self,
        clause: &str,
        clause_idx: usize,
        voice: Option<&str>,
    ) -> Option<MonoF32At24k> {
        if self.is_cancelled() {
            return None;
        }
        let trimmed = clause.trim();
        if trimmed.is_empty() {
            return None;
        }
        let voice_name = voice.unwrap_or(&self.cfg.default_voice);
        let base_freq = tts_defaults::BASE_FREQ_HZ
            + (voice_name.len() as f32 * tts_defaults::VOICE_FREQ_STEP_HZ)
                % tts_defaults::VOICE_FREQ_MOD_HZ;
        let words = trimmed.split_whitespace().count().max(1) as u32;
        let dur_ms = (words * tts_defaults::MS_PER_WORD)
            .clamp(tts_defaults::MIN_CLAUSE_MS, tts_defaults::MAX_CLAUSE_MS);
        let freq = base_freq + clause_idx as f32 * tts_defaults::CLAUSE_FREQ_STEP_HZ;
        Some(synth_tone_24k(freq, dur_ms, tts_defaults::AMPLITUDE))
    }

    pub fn synthesize_clauses(&self, clauses: &[String], voice: Option<&str>) -> MonoF32At24k {
        self.synthesize_clauses_with_hook(clauses, voice, |_, _, _| {})
    }

    pub fn synthesize_clauses_with_hook<F>(
        &self,
        clauses: &[String],
        voice: Option<&str>,
        mut on_clause: F,
    ) -> MonoF32At24k
    where
        F: FnMut(usize, &MonoF32At24k, &Self),
    {
        let mut all = Vec::new();
        for (idx, clause) in clauses.iter().enumerate() {
            if self.is_cancelled() {
                break;
            }
            if let Some(chunk) = self.synthesize_clause(clause, idx, voice) {
                all.extend_from_slice(chunk.samples());
                on_clause(idx, &chunk, self);
            }
        }
        MonoF32At24k::new(all)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clause_tts_stops_immediately_on_barge_in_cancel() {
        let tts = SherpaClauseTts::new(SherpaTtsConfig::default());
        let clauses = vec![
            "First clause is spoken now.".to_string(),
            "Second clause should be cancelled.".to_string(),
            "Third clause should never synthesize.".to_string(),
        ];

        let full = tts.synthesize_clauses(&clauses, Some("en_US-lessac"));
        let mut emitted_indices = Vec::new();
        let partial = tts.synthesize_clauses_with_hook(
            &clauses,
            Some("en_US-lessac"),
            |idx, _, engine| {
                emitted_indices.push(idx);
                if idx == 0 {
                    engine.cancel();
                }
            },
        );

        assert!(tts.is_cancelled());
        assert_eq!(emitted_indices, vec![0]);
        assert!(!partial.is_empty());
        assert!(partial.len() < full.len());
        assert!(tts.synthesize_clause("After cancel.", 1, None).is_none());
    }
}
