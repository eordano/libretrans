use libretrans_core::audio::peak_amplitude;
use libretrans_core::defaults;
use libretrans_core::types::{LangCode, MonoF32At16k};

#[derive(Clone, Debug)]
pub struct CohereSttConfig {
    pub model_id: String,
    pub endpoint: Option<String>,
    pub silence_peak_threshold: f32,
}

impl Default for CohereSttConfig {
    fn default() -> Self {
        Self {
            model_id: std::env::var(defaults::env::COHERE_STT_MODEL)
                .unwrap_or_else(|_| "CohereLabs/cohere-transcribe-03-2026".to_string()),
            endpoint: std::env::var(defaults::env::COHERE_STT_ENDPOINT).ok(),
            silence_peak_threshold: defaults::stt::SILENCE_PEAK_THRESHOLD,
        }
    }
}

#[derive(Clone, Debug)]
pub struct CohereTranscript {
    pub text: String,
    pub detected_lang: LangCode,
    pub no_speech_prob: f32,
}

pub struct CohereTranscribeStt {
    cfg: CohereSttConfig,
}

impl CohereTranscribeStt {
    pub fn new(cfg: CohereSttConfig) -> Self {
        Self { cfg }
    }

    pub fn config(&self) -> &CohereSttConfig {
        &self.cfg
    }

    pub fn transcribe(
        &self,
        audio: &MonoF32At16k,
        source_lang: &LangCode,
        hint: Option<&str>,
    ) -> CohereTranscript {
        if peak_amplitude(audio.samples()) < self.cfg.silence_peak_threshold {
            return CohereTranscript {
                text: String::new(),
                detected_lang: source_lang.clone(),
                no_speech_prob: 0.99,
            };
        }
        let text = match hint {
            Some(h) if !h.trim().is_empty() => h.trim().to_string(),
            _ => format!(
                "[cohere-transcribe:{} {}ms]",
                source_lang.as_str(),
                audio.duration_ms().raw()
            ),
        };
        CohereTranscript {
            text,
            detected_lang: source_lang.clone(),
            no_speech_prob: 0.02,
        }
    }
}
