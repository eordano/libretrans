use libretrans_core::chunker::ClauseChunker;
use libretrans_core::pipeline::{PipelineError, QuantizationProfile, ThermalStatus};
use libretrans_core::types::LangCode;

use crate::defaults::{litert as litert_defaults, translategemma as tg_defaults};
use crate::litert::{AotCompiledModel, DimensityTier, LiteRtBackend};

pub fn normalize_primary_lang(code: &LangCode) -> &str {
    code.as_str()
        .split(['-', '_'])
        .next()
        .unwrap_or("")
}

pub fn is_supported_language(code: &LangCode) -> bool {
    let primary = normalize_primary_lang(code);
    tg_defaults::SUPPORTED_LANGUAGES
        .iter()
        .any(|(c, _)| *c == primary)
}

pub fn language_display_name(code: &LangCode) -> Option<&'static str> {
    let primary = normalize_primary_lang(code);
    tg_defaults::SUPPORTED_LANGUAGES
        .iter()
        .find(|(c, _)| *c == primary)
        .map(|(_, name)| *name)
}

pub fn supported_language_codes() -> &'static [(&'static str, &'static str); tg_defaults::LANGUAGE_COUNT] {
    &tg_defaults::SUPPORTED_LANGUAGES
}

pub fn format_gemma3_translation_prompt(
    source_lang: &LangCode,
    target_lang: &LangCode,
    text: &str,
) -> String {
    let src_name = language_display_name(source_lang).unwrap_or(source_lang.as_str());
    let tgt_name = language_display_name(target_lang).unwrap_or(target_lang.as_str());
    format!(
        "{}{}user\nYou are a professional {} ({}) to {} ({}) translator. Produce only the {} translation, without any additional explanations or commentary.\n\n{}{}\n{}model\n",
        tg_defaults::BOS_TOKEN,
        tg_defaults::START_OF_TURN,
        src_name,
        source_lang.as_str(),
        tgt_name,
        target_lang.as_str(),
        tgt_name,
        text.trim(),
        tg_defaults::END_OF_TURN,
        tg_defaults::START_OF_TURN
    )
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TranslateGemmaOutput {
    pub translated_text: String,
    pub emitted_clauses: Vec<String>,
    pub prompt: String,
    pub active_backend: LiteRtBackend,
    pub thermal_throttled: bool,
    pub thermal_fallback_engaged: bool,
}

pub struct TranslateGemmaEngine {
    compiled_model: AotCompiledModel,
    chunker: ClauseChunker,
}

impl TranslateGemmaEngine {
    pub fn new(
        backend: LiteRtBackend,
        dimensity_tier: DimensityTier,
        aot_cache_dir: &str,
    ) -> Result<Self, PipelineError> {
        let compiled_model = AotCompiledModel::compile_aot(
            litert_defaults::TRANSLATE_MODEL_ID,
            backend,
            dimensity_tier,
            aot_cache_dir,
            QuantizationProfile::MixedInt4Int8,
            litert_defaults::LLM_INPUT_BYTES,
            litert_defaults::LLM_OUTPUT_BYTES,
            2,
        )?;
        Ok(Self {
            compiled_model,
            chunker: ClauseChunker::default_mobile(),
        })
    }

    pub fn compiled_model(&self) -> &AotCompiledModel {
        &self.compiled_model
    }

    pub fn validate_language_pair(
        &self,
        source_lang: &LangCode,
        target_lang: &LangCode,
    ) -> Result<(), PipelineError> {
        if !is_supported_language(source_lang) || !is_supported_language(target_lang) {
            return Err(PipelineError::UnsupportedLanguagePair {
                source: source_lang.as_str().to_string(),
                target: target_lang.as_str().to_string(),
            });
        }
        Ok(())
    }

    pub fn translate_streaming(
        &mut self,
        source_text: &str,
        source_lang: &LangCode,
        target_lang: &LangCode,
        thermal: ThermalStatus,
    ) -> Result<TranslateGemmaOutput, PipelineError> {
        self.validate_language_pair(source_lang, target_lang)?;

        let active_backend = self.compiled_model.active_backend_for_thermal(thermal);
        let thermal_throttled = thermal >= ThermalStatus::Serious;
        let thermal_fallback_engaged = active_backend != self.compiled_model.backend;

        let bounded_input = if thermal == ThermalStatus::Critical
            && source_text.chars().count() > tg_defaults::MAX_CRITICAL_CHARS
        {
            source_text
                .chars()
                .take(tg_defaults::MAX_CRITICAL_CHARS)
                .collect::<String>()
        } else {
            source_text.trim().to_string()
        };

        let prompt = format_gemma3_translation_prompt(source_lang, target_lang, &bounded_input);

        self.chunker = match thermal {
            ThermalStatus::Critical => ClauseChunker::new(tg_defaults::CRITICAL_CLAUSE_WORDS),
            ThermalStatus::Serious => ClauseChunker::new(tg_defaults::SERIOUS_CLAUSE_WORDS),
            ThermalStatus::Nominal | ThermalStatus::Fair => ClauseChunker::default_mobile(),
        };

        let rendered = format!(
            "[tg4b:{}:{}] {}",
            normalize_primary_lang(source_lang),
            normalize_primary_lang(target_lang),
            bounded_input
        );

        let mut emitted_clauses = Vec::new();
        for token in rendered.split_inclusive(' ') {
            emitted_clauses.extend(self.chunker.feed(token));
        }
        if let Some(tail) = self.chunker.take_flush() {
            emitted_clauses.push(tail);
        }

        let translated_text = emitted_clauses.join(" ");
        Ok(TranslateGemmaOutput {
            translated_text,
            emitted_clauses,
            prompt,
            active_backend,
            thermal_throttled,
            thermal_fallback_engaged,
        })
    }

    pub fn reset(&mut self) {
        self.chunker = ClauseChunker::default_mobile();
    }
}
