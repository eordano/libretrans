pub use libretrans_core as core;
pub use libretrans_default as default_stack;

#[cfg(feature = "alt-sherpa-qnn")]
pub use libretrans_alt_sherpa_qnn as alt_sherpa_qnn;
#[cfg(feature = "alt-hymt-llamacpp")]
pub use libretrans_alt_hymt_llamacpp as alt_hymt_llamacpp;
#[cfg(feature = "alt-litert-gemma")]
pub use libretrans_alt_litert_gemma as alt_litert_gemma;
#[cfg(feature = "alt-hibiki-s2s")]
pub use libretrans_alt_hibiki_s2s as alt_hibiki_s2s;
#[cfg(feature = "alt-sme2-executorch")]
pub use libretrans_alt_sme2_executorch as alt_sme2_executorch;

use libretrans_core::defaults;
use libretrans_core::pipeline::{
    PipelineError, StackCapabilities, StackKind, TranslationStack,
};
use libretrans_default::DefaultStack;

#[derive(Clone, Debug)]
pub struct StackRegistryEntry {
    pub kind: StackKind,
    pub compiled_in: bool,
    pub enabled_by_default: bool,
    pub enabled_in_env: bool,
    pub opt_in_env: Option<&'static str>,
    pub cargo_feature: Option<&'static str>,
    pub capabilities: Option<StackCapabilities>,
}

pub struct StackRegistry;

impl StackRegistry {
    pub fn list() -> Vec<StackRegistryEntry> {
        let mut out = Vec::with_capacity(6);

        let default_caps = DefaultStack::from_env().capabilities();
        out.push(StackRegistryEntry {
            kind: StackKind::DefaultSileroCohereEouLlmQwen3Tts,
            compiled_in: true,
            enabled_by_default: true,
            enabled_in_env: true,
            opt_in_env: None,
            cargo_feature: None,
            capabilities: Some(default_caps),
        });

        out.push(Self::entry_sherpa_qnn());
        out.push(Self::entry_hymt_llamacpp());
        out.push(Self::entry_litert_gemma());
        out.push(Self::entry_hibiki_s2s());
        out.push(Self::entry_sme2_executorch());

        out
    }

    pub fn active_stack_kind_from_env() -> StackKind {
        std::env::var(defaults::env::LIBRETRANS_STACK)
            .ok()
            .and_then(|v| StackKind::parse(&v))
            .unwrap_or(StackKind::DefaultSileroCohereEouLlmQwen3Tts)
    }

    pub fn build_from_env() -> Result<Box<dyn TranslationStack>, PipelineError> {
        let kind = Self::active_stack_kind_from_env();
        Self::build(kind, false)
    }

    pub fn build(
        kind: StackKind,
        explicit_opt_in: bool,
    ) -> Result<Box<dyn TranslationStack>, PipelineError> {
        match kind {
            StackKind::DefaultSileroCohereEouLlmQwen3Tts => {
                Ok(Box::new(DefaultStack::from_env()))
            }
            StackKind::AltSherpaQnn => Self::build_sherpa_qnn(explicit_opt_in),
            StackKind::AltHyMtLlamaCpp => Self::build_hymt_llamacpp(explicit_opt_in),
            StackKind::AltLiteRtGemma => Self::build_litert_gemma(explicit_opt_in),
            StackKind::AltHibikiS2s => Self::build_hibiki_s2s(explicit_opt_in),
            StackKind::AltSme2ExecuTorch => Self::build_sme2_executorch(explicit_opt_in),
        }
    }

    fn entry_sherpa_qnn() -> StackRegistryEntry {
        #[cfg(feature = "alt-sherpa-qnn")]
        {
            StackRegistryEntry {
                kind: StackKind::AltSherpaQnn,
                compiled_in: true,
                enabled_by_default: false,
                enabled_in_env: libretrans_alt_sherpa_qnn::is_enabled_in_env(),
                opt_in_env: Some(defaults::env::ENABLE_ALT_SHERPA_QNN),
                cargo_feature: Some("alt-sherpa-qnn"),
                capabilities: Some(libretrans_alt_sherpa_qnn::SherpaQnnStack::capabilities_descriptor()),
            }
        }
        #[cfg(not(feature = "alt-sherpa-qnn"))]
        {
            StackRegistryEntry {
                kind: StackKind::AltSherpaQnn,
                compiled_in: false,
                enabled_by_default: false,
                enabled_in_env: false,
                opt_in_env: Some(defaults::env::ENABLE_ALT_SHERPA_QNN),
                cargo_feature: Some("alt-sherpa-qnn"),
                capabilities: None,
            }
        }
    }

    fn entry_hymt_llamacpp() -> StackRegistryEntry {
        #[cfg(feature = "alt-hymt-llamacpp")]
        {
            StackRegistryEntry {
                kind: StackKind::AltHyMtLlamaCpp,
                compiled_in: true,
                enabled_by_default: false,
                enabled_in_env: libretrans_alt_hymt_llamacpp::is_enabled_in_env(),
                opt_in_env: Some(defaults::env::ENABLE_ALT_HYMT_LLAMACPP),
                cargo_feature: Some("alt-hymt-llamacpp"),
                capabilities: Some(libretrans_alt_hymt_llamacpp::HyMtLlamaCppStack::capabilities_descriptor()),
            }
        }
        #[cfg(not(feature = "alt-hymt-llamacpp"))]
        {
            StackRegistryEntry {
                kind: StackKind::AltHyMtLlamaCpp,
                compiled_in: false,
                enabled_by_default: false,
                enabled_in_env: false,
                opt_in_env: Some(defaults::env::ENABLE_ALT_HYMT_LLAMACPP),
                cargo_feature: Some("alt-hymt-llamacpp"),
                capabilities: None,
            }
        }
    }

    fn entry_litert_gemma() -> StackRegistryEntry {
        #[cfg(feature = "alt-litert-gemma")]
        {
            StackRegistryEntry {
                kind: StackKind::AltLiteRtGemma,
                compiled_in: true,
                enabled_by_default: false,
                enabled_in_env: libretrans_alt_litert_gemma::is_enabled_in_env(),
                opt_in_env: Some(defaults::env::ENABLE_ALT_LITERT_GEMMA),
                cargo_feature: Some("alt-litert-gemma"),
                capabilities: Some(libretrans_alt_litert_gemma::LiteRtGemmaStack::capabilities_descriptor()),
            }
        }
        #[cfg(not(feature = "alt-litert-gemma"))]
        {
            StackRegistryEntry {
                kind: StackKind::AltLiteRtGemma,
                compiled_in: false,
                enabled_by_default: false,
                enabled_in_env: false,
                opt_in_env: Some(defaults::env::ENABLE_ALT_LITERT_GEMMA),
                cargo_feature: Some("alt-litert-gemma"),
                capabilities: None,
            }
        }
    }

    fn entry_hibiki_s2s() -> StackRegistryEntry {
        #[cfg(feature = "alt-hibiki-s2s")]
        {
            StackRegistryEntry {
                kind: StackKind::AltHibikiS2s,
                compiled_in: true,
                enabled_by_default: false,
                enabled_in_env: libretrans_alt_hibiki_s2s::is_enabled_in_env(),
                opt_in_env: Some(defaults::env::ENABLE_ALT_HIBIKI_S2S),
                cargo_feature: Some("alt-hibiki-s2s"),
                capabilities: Some(libretrans_alt_hibiki_s2s::HibikiS2sStack::capabilities_descriptor()),
            }
        }
        #[cfg(not(feature = "alt-hibiki-s2s"))]
        {
            StackRegistryEntry {
                kind: StackKind::AltHibikiS2s,
                compiled_in: false,
                enabled_by_default: false,
                enabled_in_env: false,
                opt_in_env: Some(defaults::env::ENABLE_ALT_HIBIKI_S2S),
                cargo_feature: Some("alt-hibiki-s2s"),
                capabilities: None,
            }
        }
    }

    fn entry_sme2_executorch() -> StackRegistryEntry {
        #[cfg(feature = "alt-sme2-executorch")]
        {
            StackRegistryEntry {
                kind: StackKind::AltSme2ExecuTorch,
                compiled_in: true,
                enabled_by_default: false,
                enabled_in_env: libretrans_alt_sme2_executorch::is_enabled_in_env(),
                opt_in_env: Some(defaults::env::ENABLE_ALT_SME2_EXECUTORCH),
                cargo_feature: Some("alt-sme2-executorch"),
                capabilities: Some(
                    libretrans_alt_sme2_executorch::Sme2ExecuTorchStack::capabilities_descriptor(),
                ),
            }
        }
        #[cfg(not(feature = "alt-sme2-executorch"))]
        {
            StackRegistryEntry {
                kind: StackKind::AltSme2ExecuTorch,
                compiled_in: false,
                enabled_by_default: false,
                enabled_in_env: false,
                opt_in_env: Some(defaults::env::ENABLE_ALT_SME2_EXECUTORCH),
                cargo_feature: Some("alt-sme2-executorch"),
                capabilities: None,
            }
        }
    }

    fn build_sherpa_qnn(explicit_opt_in: bool) -> Result<Box<dyn TranslationStack>, PipelineError> {
        #[cfg(feature = "alt-sherpa-qnn")]
        {
            let mut cfg = libretrans_alt_sherpa_qnn::SherpaQnnConfig::from_env();
            if explicit_opt_in {
                cfg.enabled = true;
            }
            Ok(Box::new(libretrans_alt_sherpa_qnn::SherpaQnnStack::new(cfg)?))
        }
        #[cfg(not(feature = "alt-sherpa-qnn"))]
        {
            let _ = explicit_opt_in;
            Err(PipelineError::Disabled {
                stack: StackKind::AltSherpaQnn.id(),
                env_var: defaults::env::ENABLE_ALT_SHERPA_QNN,
            })
        }
    }

    fn build_hymt_llamacpp(explicit_opt_in: bool) -> Result<Box<dyn TranslationStack>, PipelineError> {
        #[cfg(feature = "alt-hymt-llamacpp")]
        {
            let mut cfg = libretrans_alt_hymt_llamacpp::HyMtLlamaCppConfig::from_env();
            if explicit_opt_in {
                cfg.enabled = true;
            }
            Ok(Box::new(libretrans_alt_hymt_llamacpp::HyMtLlamaCppStack::new(cfg)?))
        }
        #[cfg(not(feature = "alt-hymt-llamacpp"))]
        {
            let _ = explicit_opt_in;
            Err(PipelineError::Disabled {
                stack: StackKind::AltHyMtLlamaCpp.id(),
                env_var: defaults::env::ENABLE_ALT_HYMT_LLAMACPP,
            })
        }
    }

    fn build_litert_gemma(explicit_opt_in: bool) -> Result<Box<dyn TranslationStack>, PipelineError> {
        #[cfg(feature = "alt-litert-gemma")]
        {
            let mut cfg = libretrans_alt_litert_gemma::LiteRtGemmaConfig::from_env();
            if explicit_opt_in {
                cfg.enabled = true;
            }
            Ok(Box::new(libretrans_alt_litert_gemma::LiteRtGemmaStack::new(cfg)?))
        }
        #[cfg(not(feature = "alt-litert-gemma"))]
        {
            let _ = explicit_opt_in;
            Err(PipelineError::Disabled {
                stack: StackKind::AltLiteRtGemma.id(),
                env_var: defaults::env::ENABLE_ALT_LITERT_GEMMA,
            })
        }
    }

    fn build_hibiki_s2s(explicit_opt_in: bool) -> Result<Box<dyn TranslationStack>, PipelineError> {
        #[cfg(feature = "alt-hibiki-s2s")]
        {
            let mut cfg = libretrans_alt_hibiki_s2s::HibikiS2sConfig::from_env();
            if explicit_opt_in {
                cfg.enabled = true;
            }
            Ok(Box::new(libretrans_alt_hibiki_s2s::HibikiS2sStack::new(cfg)?))
        }
        #[cfg(not(feature = "alt-hibiki-s2s"))]
        {
            let _ = explicit_opt_in;
            Err(PipelineError::Disabled {
                stack: StackKind::AltHibikiS2s.id(),
                env_var: defaults::env::ENABLE_ALT_HIBIKI_S2S,
            })
        }
    }

    fn build_sme2_executorch(explicit_opt_in: bool) -> Result<Box<dyn TranslationStack>, PipelineError> {
        #[cfg(feature = "alt-sme2-executorch")]
        {
            let mut cfg = libretrans_alt_sme2_executorch::Sme2ExecuTorchConfig::from_env();
            if explicit_opt_in {
                cfg.enabled = true;
            }
            Ok(Box::new(
                libretrans_alt_sme2_executorch::Sme2ExecuTorchStack::new(cfg)?,
            ))
        }
        #[cfg(not(feature = "alt-sme2-executorch"))]
        {
            let _ = explicit_opt_in;
            Err(PipelineError::Disabled {
                stack: StackKind::AltSme2ExecuTorch.id(),
                env_var: defaults::env::ENABLE_ALT_SME2_EXECUTORCH,
            })
        }
    }
}
