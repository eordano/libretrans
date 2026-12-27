use libretrans_core::audio::synth_tone_24k;
use libretrans_core::defaults;
use libretrans_core::types::MonoF32At24k;

#[derive(Clone, Debug)]
pub struct Qwen3TtsConfig {
    pub model_id: String,
    pub codec_hz: f32,
    pub rvq_quantizers: usize,
    pub default_voice: String,
}

impl Default for Qwen3TtsConfig {
    fn default() -> Self {
        Self {
            model_id: std::env::var(defaults::env::QWEN3_TTS_MODEL)
                .unwrap_or_else(|_| "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice".to_string()),
            codec_hz: 12.0,
            rvq_quantizers: 16,
            default_voice: "default_custom".to_string(),
        }
    }
}

pub struct Qwen3Tts {
    cfg: Qwen3TtsConfig,
    cancelled: bool,
}

impl Qwen3Tts {
    pub fn new(cfg: Qwen3TtsConfig) -> Self {
        Self {
            cfg,
            cancelled: false,
        }
    }

    pub fn config(&self) -> &Qwen3TtsConfig {
        &self.cfg
    }

    pub fn cancel(&mut self) {
        self.cancelled = true;
    }

    pub fn reset(&mut self) {
        self.cancelled = false;
    }

    pub fn synthesize_clauses(&mut self, clauses: &[String], voice: Option<&str>) -> MonoF32At24k {
        self.cancelled = false;
        let voice_name = voice.unwrap_or(&self.cfg.default_voice);
        let base_freq = 210.0 + (voice_name.len() as f32 * 7.0) % 90.0;
        let mut all = Vec::new();
        for (idx, clause) in clauses.iter().enumerate() {
            if self.cancelled {
                break;
            }
            let words = clause.split_whitespace().count().max(1) as u32;
            let dur_ms = (words * 140).clamp(120, 1200);
            let tone = synth_tone_24k(base_freq + idx as f32 * 18.0, dur_ms, 0.25);
            all.extend_from_slice(tone.samples());
        }
        MonoF32At24k::new(all)
    }
}
