use libretrans_core::chunker::ClauseChunker;
use libretrans_core::defaults;
use libretrans_core::types::LangCode;

#[derive(Clone, Debug)]
pub struct TranslationLlmConfig {
    pub base_url: Option<String>,
    pub model: String,
    pub max_context_turns: usize,
}

impl Default for TranslationLlmConfig {
    fn default() -> Self {
        Self {
            base_url: std::env::var(defaults::env::LLM_BASE_URL).ok(),
            model: std::env::var(defaults::env::LLM_MODEL)
                .unwrap_or_else(|_| "RedHatAI/Qwen3.6-35B-A3B-NVFP4".to_string()),
            max_context_turns: defaults::eou::CONTEXT_TURNS as usize,
        }
    }
}

pub struct TranslationLlm {
    cfg: TranslationLlmConfig,
    history: Vec<(String, String)>,
}

impl TranslationLlm {
    pub fn new(cfg: TranslationLlmConfig) -> Self {
        Self {
            cfg,
            history: Vec::new(),
        }
    }

    pub fn config(&self) -> &TranslationLlmConfig {
        &self.cfg
    }

    pub fn reset(&mut self) {
        self.history.clear();
    }

    pub fn translate_streaming(
        &mut self,
        source_text: &str,
        source_lang: &LangCode,
        target_lang: &LangCode,
    ) -> (String, Vec<String>) {
        let translated = if source_lang == target_lang {
            source_text.to_string()
        } else {
            format!("[{}:{}] {}", source_lang.as_str(), target_lang.as_str(), source_text)
        };
        let mut chunker = ClauseChunker::default_mobile();
        let mut clauses = Vec::new();
        for token in translated.split_inclusive(' ') {
            clauses.extend(chunker.feed(token));
        }
        if let Some(tail) = chunker.take_flush() {
            clauses.push(tail);
        }
        self.history.push((source_text.to_string(), translated.clone()));
        if self.history.len() > self.cfg.max_context_turns {
            let excess = self.history.len() - self.cfg.max_context_turns;
            self.history.drain(..excess);
        }
        (translated, clauses)
    }
}
