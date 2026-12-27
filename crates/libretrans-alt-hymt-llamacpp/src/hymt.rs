use libretrans_core::chunker::ClauseChunker;
use libretrans_core::pipeline::{PipelineError, QuantizationProfile, ThermalStatus};
use libretrans_core::types::LangCode;

use crate::defaults;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HyMtQuantProfile {
    Sherry125Bit,
    Q4KM,
    Q80,
}

impl HyMtQuantProfile {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sherry125Bit => "sherry-1.25bit",
            Self::Q4KM => "q4_k_m",
            Self::Q80 => "q8_0",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "sherry" | "sherry125" | "sherry-1.25bit" | "iq1_s_sherry" | "1.25bit" => {
                Some(Self::Sherry125Bit)
            }
            "q4km" | "q4_k_m" | "q4-k-m" | "q4" => Some(Self::Q4KM),
            "q80" | "q8_0" | "q8-0" | "q8" => Some(Self::Q80),
            _ => None,
        }
    }

    pub fn bits_per_weight(self) -> f32 {
        match self {
            Self::Sherry125Bit => defaults::hymt::BITS_SHERRY_125,
            Self::Q4KM => defaults::hymt::BITS_Q4_K_M,
            Self::Q80 => defaults::hymt::BITS_Q8_0,
        }
    }

    pub fn gguf_suffix(self) -> &'static str {
        match self {
            Self::Sherry125Bit => "IQ1_S_SHERRY",
            Self::Q4KM => "Q4_K_M",
            Self::Q80 => "Q8_0",
        }
    }

    pub fn to_core_quantization(self) -> QuantizationProfile {
        match self {
            Self::Sherry125Bit => QuantizationProfile::Sub2BitSherry,
            Self::Q4KM => QuantizationProfile::MixedInt4Int8,
            Self::Q80 => QuantizationProfile::Int8PerChannel,
        }
    }

    pub fn downgrade_for_thermal(self, thermal: ThermalStatus) -> Self {
        match thermal {
            ThermalStatus::Nominal => self,
            ThermalStatus::Fair => match self {
                Self::Q80 => Self::Q4KM,
                other => other,
            },
            ThermalStatus::Serious | ThermalStatus::Critical => Self::Sherry125Bit,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HyMtVersion {
    HyMt2_1_8B,
    HyMt3_7B,
}

impl HyMtVersion {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::HyMt2_1_8B => "HY-MT2-1.8B",
            Self::HyMt3_7B => "HY-MT3-7B",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "hymt2" | "hy-mt2" | "hy-mt2-1.8b" | "hymt2-1.8b" | "1.8b" => Some(Self::HyMt2_1_8B),
            "hymt3" | "hy-mt3" | "hy-mt3-7b" | "hymt3-7b" | "7b" => Some(Self::HyMt3_7B),
            _ => None,
        }
    }

    pub fn supported_language_count(self) -> usize {
        match self {
            Self::HyMt2_1_8B => defaults::hymt::HYMT2_LANG_COUNT,
            Self::HyMt3_7B => defaults::hymt::HYMT3_LANG_COUNT,
        }
    }

    pub fn supports_language(self, lang: &LangCode) -> bool {
        let base = base_lang_subtag(lang.as_str());
        if defaults::hymt::HYMT2_LANGS.contains(&base) {
            return true;
        }
        match self {
            Self::HyMt2_1_8B => false,
            Self::HyMt3_7B => defaults::hymt::HYMT3_EXTRA_LANGS.contains(&base),
        }
    }

    pub fn supports_pair(self, source: &LangCode, target: &LangCode) -> bool {
        self.supports_language(source) && self.supports_language(target)
    }
}

fn base_lang_subtag(code: &str) -> &str {
    let trimmed = code.trim();
    trimmed
        .split(['-', '_'])
        .next()
        .unwrap_or(trimmed)
}

#[derive(Clone, Debug, PartialEq)]
pub struct HyMtModelSpec {
    pub version: HyMtVersion,
    pub quant: HyMtQuantProfile,
    pub gguf_filename: String,
    pub weights_ram_mb: u32,
    pub kv_cache_ram_mb: u32,
    pub total_stack_ram_mb: u32,
    pub prefill_tok_per_sec: f32,
    pub decode_tok_per_sec: f32,
    pub estimated_translation_ms: u32,
}

pub fn select_gguf_profile(
    version: HyMtVersion,
    quant: HyMtQuantProfile,
    use_hexagon_prefill: bool,
) -> HyMtModelSpec {
    let weights_ram_mb = match (version, quant) {
        (HyMtVersion::HyMt2_1_8B, HyMtQuantProfile::Sherry125Bit) => {
            defaults::hymt::WEIGHTS_RAM_HYMT2_SHERRY_MB
        }
        (HyMtVersion::HyMt2_1_8B, HyMtQuantProfile::Q4KM) => {
            defaults::hymt::WEIGHTS_RAM_HYMT2_Q4KM_MB
        }
        (HyMtVersion::HyMt2_1_8B, HyMtQuantProfile::Q80) => {
            defaults::hymt::WEIGHTS_RAM_HYMT2_Q80_MB
        }
        (HyMtVersion::HyMt3_7B, HyMtQuantProfile::Sherry125Bit) => {
            defaults::hymt::WEIGHTS_RAM_HYMT3_SHERRY_MB
        }
        (HyMtVersion::HyMt3_7B, HyMtQuantProfile::Q4KM) => {
            defaults::hymt::WEIGHTS_RAM_HYMT3_Q4KM_MB
        }
        (HyMtVersion::HyMt3_7B, HyMtQuantProfile::Q80) => {
            defaults::hymt::WEIGHTS_RAM_HYMT3_Q80_MB
        }
    };
    let kv_cache_ram_mb = match version {
        HyMtVersion::HyMt2_1_8B => defaults::hymt::KV_CACHE_RAM_HYMT2_MB,
        HyMtVersion::HyMt3_7B => defaults::hymt::KV_CACHE_RAM_HYMT3_MB,
    };
    let total_stack_ram_mb =
        defaults::hymt::BASE_RUNTIME_RAM_MB + weights_ram_mb + kv_cache_ram_mb;

    let base_prefill = match (use_hexagon_prefill, quant) {
        (true, HyMtQuantProfile::Sherry125Bit) => defaults::hymt::PREFILL_TPS_HYMT2_HEXAGON_SHERRY,
        (true, HyMtQuantProfile::Q4KM) => defaults::hymt::PREFILL_TPS_HYMT2_HEXAGON_Q4KM,
        (true, HyMtQuantProfile::Q80) => defaults::hymt::PREFILL_TPS_HYMT2_HEXAGON_Q80,
        (false, HyMtQuantProfile::Sherry125Bit) => defaults::hymt::PREFILL_TPS_HYMT2_CPU_SHERRY,
        (false, HyMtQuantProfile::Q4KM) => defaults::hymt::PREFILL_TPS_HYMT2_CPU_Q4KM,
        (false, HyMtQuantProfile::Q80) => defaults::hymt::PREFILL_TPS_HYMT2_CPU_Q80,
    };
    let base_decode = match quant {
        HyMtQuantProfile::Sherry125Bit => defaults::hymt::DECODE_TPS_HYMT2_SHERRY,
        HyMtQuantProfile::Q4KM => defaults::hymt::DECODE_TPS_HYMT2_Q4KM,
        HyMtQuantProfile::Q80 => defaults::hymt::DECODE_TPS_HYMT2_Q80,
    };

    let scale = match version {
        HyMtVersion::HyMt2_1_8B => 1.0,
        HyMtVersion::HyMt3_7B => defaults::hymt::HYMT3_SPEED_DIVISOR,
    };
    let prefill_tok_per_sec = base_prefill / scale;
    let decode_tok_per_sec = base_decode / scale;
    let prefill_ms = (48.0 / prefill_tok_per_sec) * 1000.0;
    let decode_first_clause_ms = (14.0 / decode_tok_per_sec) * 1000.0;
    let estimated_translation_ms = (prefill_ms + decode_first_clause_ms).round() as u32;

    let gguf_filename = format!("{}-{}.gguf", version.as_str(), quant.gguf_suffix());

    HyMtModelSpec {
        version,
        quant,
        gguf_filename,
        weights_ram_mb,
        kv_cache_ram_mb,
        total_stack_ram_mb,
        prefill_tok_per_sec,
        decode_tok_per_sec,
        estimated_translation_ms,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HexagonHtpPrefillPlan {
    pub enabled: bool,
    pub dsp_domain: &'static str,
    pub unsigned_pd: bool,
    pub skeleton_lib: &'static str,
    pub htp_arch: &'static str,
    pub prefill_chunk_tokens: u32,
    pub decode_backend: &'static str,
    pub fastrpc_session_flags: u32,
}

impl HexagonHtpPrefillPlan {
    pub fn build(
        use_hexagon_prefill: bool,
        quant: HyMtQuantProfile,
        thermal: ThermalStatus,
    ) -> Self {
        let throttled = thermal >= ThermalStatus::Serious;
        let prefill_chunk_tokens = if throttled {
            defaults::hymt::HEXAGON_PREFILL_CHUNK_THROTTLED
        } else {
            defaults::hymt::HEXAGON_PREFILL_CHUNK_NOMINAL
        };
        let decode_backend = match (throttled, quant) {
            (true, _) => defaults::hymt::DECODE_BACKEND_CPU_ONLY,
            (false, HyMtQuantProfile::Sherry125Bit) => defaults::hymt::DECODE_BACKEND_CPU_ONLY,
            (false, _) => defaults::hymt::DECODE_BACKEND_HYBRID,
        };
        let qos_flag = if throttled {
            defaults::hymt::HEXAGON_FASTRPC_QOS_LOW_POWER_FLAG
        } else {
            defaults::hymt::HEXAGON_FASTRPC_QOS_HIGH_FLAG
        };
        let fastrpc_session_flags = if use_hexagon_prefill {
            defaults::hymt::HEXAGON_FASTRPC_UNSIGNED_PD_FLAG | qos_flag
        } else {
            0
        };
        Self {
            enabled: use_hexagon_prefill,
            dsp_domain: defaults::hymt::HEXAGON_DSP_DOMAIN,
            unsigned_pd: use_hexagon_prefill,
            skeleton_lib: defaults::hymt::HEXAGON_SKELETON_LIB,
            htp_arch: defaults::hymt::HEXAGON_HTP_ARCH,
            prefill_chunk_tokens,
            decode_backend,
            fastrpc_session_flags,
        }
    }

    pub fn llama_cpp_args(&self, spec: &HyMtModelSpec) -> Vec<String> {
        let mut args = vec![
            "-m".to_string(),
            spec.gguf_filename.clone(),
            "-c".to_string(),
            defaults::hymt::KV_MAX_TOKENS.to_string(),
            "-b".to_string(),
            self.prefill_chunk_tokens.to_string(),
        ];
        if self.enabled {
            args.push("--hexagon-prefill".to_string());
            args.push("--hexagon-dsp-domain".to_string());
            args.push(self.dsp_domain.to_string());
            args.push("--hexagon-skel".to_string());
            args.push(self.skeleton_lib.to_string());
            if self.unsigned_pd {
                args.push("--fastrpc-unsigned-pd".to_string());
            }
        }
        args.push("--decode-backend".to_string());
        args.push(self.decode_backend.to_string());
        args
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvContextEntry {
    pub source: String,
    pub target: String,
    pub estimated_tokens: usize,
}

#[derive(Clone, Debug)]
pub struct RollingKvWindow {
    max_turns: usize,
    max_tokens: usize,
    entries: Vec<KvContextEntry>,
    total_tokens: usize,
    evicted_turns: usize,
}

impl Default for RollingKvWindow {
    fn default() -> Self {
        Self::new(defaults::hymt::KV_MAX_TURNS, defaults::hymt::KV_MAX_TOKENS)
    }
}

impl RollingKvWindow {
    pub fn new(max_turns: usize, max_tokens: usize) -> Self {
        Self {
            max_turns: max_turns.max(1),
            max_tokens: max_tokens.max(16),
            entries: Vec::new(),
            total_tokens: 0,
            evicted_turns: 0,
        }
    }

    pub fn push(&mut self, source: String, target: String) {
        let estimated_tokens = estimate_tokens(&source) + estimate_tokens(&target);
        self.total_tokens += estimated_tokens;
        self.entries.push(KvContextEntry {
            source,
            target,
            estimated_tokens,
        });
        while self.entries.len() > self.max_turns
            || (self.entries.len() > 1 && self.total_tokens > self.max_tokens)
        {
            let removed = self.entries.remove(0);
            self.total_tokens = self.total_tokens.saturating_sub(removed.estimated_tokens);
            self.evicted_turns += 1;
        }
    }

    pub fn entries(&self) -> &[KvContextEntry] {
        &self.entries
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn total_tokens(&self) -> usize {
        self.total_tokens
    }

    pub fn evicted_turns(&self) -> usize {
        self.evicted_turns
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.total_tokens = 0;
        self.evicted_turns = 0;
    }
}

fn estimate_tokens(text: &str) -> usize {
    let chars = text.chars().count();
    (chars / defaults::hymt::AVG_CHARS_PER_TOKEN).max(1)
}

#[derive(Clone, Debug)]
pub struct HyMtTranslationResult {
    pub translated_text: String,
    pub clauses: Vec<String>,
    pub active_quant: HyMtQuantProfile,
    pub thermal_downgraded: bool,
    pub spec: HyMtModelSpec,
    pub prefill_plan: HexagonHtpPrefillPlan,
    pub kv_tokens_used: usize,
}

pub struct HyMtTranslator {
    version: HyMtVersion,
    quant_profile: HyMtQuantProfile,
    use_hexagon_prefill: bool,
    kv_window: RollingKvWindow,
}

impl HyMtTranslator {
    pub fn new(
        version: HyMtVersion,
        quant_profile: HyMtQuantProfile,
        use_hexagon_prefill: bool,
    ) -> Self {
        Self {
            version,
            quant_profile,
            use_hexagon_prefill,
            kv_window: RollingKvWindow::default(),
        }
    }

    pub fn version(&self) -> HyMtVersion {
        self.version
    }

    pub fn configured_quant(&self) -> HyMtQuantProfile {
        self.quant_profile
    }

    pub fn kv_window(&self) -> &RollingKvWindow {
        &self.kv_window
    }

    pub fn reset(&mut self) {
        self.kv_window.clear();
    }

    pub fn validate_languages(
        &self,
        source_lang: &LangCode,
        target_lang: &LangCode,
    ) -> Result<(), PipelineError> {
        if !self.version.supports_pair(source_lang, target_lang) {
            return Err(PipelineError::UnsupportedLanguagePair {
                source: source_lang.as_str().to_string(),
                target: target_lang.as_str().to_string(),
            });
        }
        Ok(())
    }

    pub fn effective_plan(
        &self,
        thermal: ThermalStatus,
    ) -> (HyMtModelSpec, HexagonHtpPrefillPlan, bool) {
        let effective_quant = self.quant_profile.downgrade_for_thermal(thermal);
        let downgraded = effective_quant != self.quant_profile;
        let spec = select_gguf_profile(self.version, effective_quant, self.use_hexagon_prefill);
        let plan = HexagonHtpPrefillPlan::build(self.use_hexagon_prefill, effective_quant, thermal);
        (spec, plan, downgraded)
    }

    pub fn translate_streaming(
        &mut self,
        source_text: &str,
        source_lang: &LangCode,
        target_lang: &LangCode,
        thermal: ThermalStatus,
    ) -> Result<HyMtTranslationResult, PipelineError> {
        self.validate_languages(source_lang, target_lang)?;
        let (spec, prefill_plan, thermal_downgraded) = self.effective_plan(thermal);
        let active_quant = spec.quant;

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

        self.kv_window
            .push(source_text.trim().to_string(), translated_text.clone());

        Ok(HyMtTranslationResult {
            translated_text,
            clauses,
            active_quant,
            thermal_downgraded,
            spec,
            prefill_plan,
            kv_tokens_used: self.kv_window.total_tokens(),
        })
    }
}
