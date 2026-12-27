use libretrans_core::chunker::ClauseChunker;
use libretrans_core::pipeline::PipelineError;
use libretrans_core::types::LangCode;

use crate::defaults::{models as model_defaults, nmt as nmt_defaults};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompactNmtEngine {
    Bergamot,
    Nllb200Distilled600M,
}

impl Default for CompactNmtEngine {
    fn default() -> Self {
        Self::Bergamot
    }
}

impl CompactNmtEngine {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bergamot => nmt_defaults::BERGAMOT_ID,
            Self::Nllb200Distilled600M => nmt_defaults::NLLB_ID,
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bergamot" | "fast" => Some(Self::Bergamot),
            "nllb" | "nllb200" | "nllb-200" | "nllb-200-distilled-600m" => {
                Some(Self::Nllb200Distilled600M)
            }
            _ => None,
        }
    }

    pub fn model_stem(self) -> &'static str {
        match self {
            Self::Bergamot => model_defaults::BERGAMOT_STEM,
            Self::Nllb200Distilled600M => model_defaults::NLLB_STEM,
        }
    }

    pub fn base_latency_ms(self) -> u32 {
        match self {
            Self::Bergamot => nmt_defaults::BERGAMOT_BASE_MS,
            Self::Nllb200Distilled600M => nmt_defaults::NLLB_BASE_MS,
        }
    }

    pub fn supports_fast_pair(source: &LangCode, target: &LangCode) -> bool {
        nmt_defaults::BERGAMOT_FAST_LANGS.contains(&source.as_str())
            && nmt_defaults::BERGAMOT_FAST_LANGS.contains(&target.as_str())
    }
}

#[derive(Clone, Debug)]
pub struct CompactNmtConfig {
    pub preferred_engine: CompactNmtEngine,
    pub max_context_turns: usize,
}

impl Default for CompactNmtConfig {
    fn default() -> Self {
        Self {
            preferred_engine: CompactNmtEngine::default(),
            max_context_turns: nmt_defaults::MAX_CONTEXT_TURNS,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TranslationResult {
    pub translated_text: String,
    pub clauses: Vec<String>,
    pub engine_used: CompactNmtEngine,
    pub latency_ms: u32,
}

pub struct CompactNmtTranslator {
    cfg: CompactNmtConfig,
    history: Vec<(String, String)>,
}

impl CompactNmtTranslator {
    pub fn new(cfg: CompactNmtConfig) -> Self {
        Self {
            cfg,
            history: Vec::new(),
        }
    }

    pub fn config(&self) -> &CompactNmtConfig {
        &self.cfg
    }

    pub fn reset(&mut self) {
        self.history.clear();
    }

    pub fn resolve_engine(
        &self,
        source_lang: &LangCode,
        target_lang: &LangCode,
    ) -> Result<CompactNmtEngine, PipelineError> {
        if source_lang.as_str().is_empty() || target_lang.as_str().is_empty() {
            return Err(PipelineError::UnsupportedLanguagePair {
                source: source_lang.as_str().to_string(),
                target: target_lang.as_str().to_string(),
            });
        }
        match self.cfg.preferred_engine {
            CompactNmtEngine::Bergamot
                if CompactNmtEngine::supports_fast_pair(source_lang, target_lang) =>
            {
                Ok(CompactNmtEngine::Bergamot)
            }
            CompactNmtEngine::Bergamot => Ok(CompactNmtEngine::Nllb200Distilled600M),
            CompactNmtEngine::Nllb200Distilled600M => Ok(CompactNmtEngine::Nllb200Distilled600M),
        }
    }

    pub fn translate_streaming(
        &mut self,
        source_text: &str,
        source_lang: &LangCode,
        target_lang: &LangCode,
    ) -> Result<TranslationResult, PipelineError> {
        let engine_used = self.resolve_engine(source_lang, target_lang)?;
        let translated_text = if source_lang == target_lang {
            source_text.trim().to_string()
        } else {
            format!(
                "[{}:{}] {}",
                source_lang.as_str(),
                target_lang.as_str(),
                source_text.trim()
            )
        };

        let mut chunker = ClauseChunker::default_mobile();
        let mut clauses = Vec::new();
        for token in translated_text.split_inclusive(' ') {
            clauses.extend(chunker.feed(token));
        }
        if let Some(tail) = chunker.take_flush() {
            clauses.push(tail);
        }

        self.history
            .push((source_text.to_string(), translated_text.clone()));
        if self.history.len() > self.cfg.max_context_turns {
            let excess = self.history.len() - self.cfg.max_context_turns;
            self.history.drain(..excess);
        }

        Ok(TranslationResult {
            translated_text,
            clauses,
            engine_used,
            latency_ms: engine_used.base_latency_ms(),
        })
    }

    pub fn translate_clauses(
        &mut self,
        source_clauses: &[String],
        source_lang: &LangCode,
        target_lang: &LangCode,
    ) -> Result<TranslationResult, PipelineError> {
        let joined = source_clauses
            .iter()
            .map(|c| c.trim())
            .filter(|c| !c.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        self.translate_streaming(&joined, source_lang, target_lang)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bergamot_handles_fast_pair_and_falls_back_to_nllb_for_rare_pair() {
        let mut nmt = CompactNmtTranslator::new(CompactNmtConfig::default());
        let fast = nmt
            .translate_streaming(
                "Please take the next train, and call me when you arrive.",
                &LangCode::new("en"),
                &LangCode::new("es"),
            )
            .unwrap();
        assert_eq!(fast.engine_used, CompactNmtEngine::Bergamot);
        assert!(fast.translated_text.contains("[en:es]"));
        assert!(!fast.clauses.is_empty());

        let fallback = nmt
            .translate_streaming(
                "Welcome to the translation bridge.",
                &LangCode::new("en"),
                &LangCode::new("sw"),
            )
            .unwrap();
        assert_eq!(fallback.engine_used, CompactNmtEngine::Nllb200Distilled600M);
        assert!(fallback.translated_text.contains("[en:sw]"));
    }

    #[test]
    fn rejects_empty_language_code() {
        let mut nmt = CompactNmtTranslator::new(CompactNmtConfig::default());
        let err = nmt
            .translate_streaming("hello", &LangCode::new(""), &LangCode::new("es"))
            .unwrap_err();
        assert!(matches!(err, PipelineError::UnsupportedLanguagePair { .. }));
    }
}
