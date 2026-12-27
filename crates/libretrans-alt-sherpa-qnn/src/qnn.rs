use std::path::PathBuf;

use libretrans_core::pipeline::ThermalStatus;

use crate::defaults::qnn as qnn_defaults;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HexagonHtpArch {
    V73,
    V75,
    V79,
    V81,
}

impl HexagonHtpArch {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::V73 => qnn_defaults::ARCH_V73,
            Self::V75 => qnn_defaults::ARCH_V75,
            Self::V79 => qnn_defaults::ARCH_V79,
            Self::V81 => qnn_defaults::ARCH_V81,
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "v73" | "73" => Some(Self::V73),
            "v75" | "75" => Some(Self::V75),
            "v79" | "79" => Some(Self::V79),
            "v81" | "81" => Some(Self::V81),
            _ => None,
        }
    }

    pub fn stub_library(self) -> &'static str {
        match self {
            Self::V73 => qnn_defaults::STUB_V73,
            Self::V75 => qnn_defaults::STUB_V75,
            Self::V79 => qnn_defaults::STUB_V79,
            Self::V81 => qnn_defaults::STUB_V81,
        }
    }

    pub fn skel_library(self) -> &'static str {
        match self {
            Self::V73 => qnn_defaults::SKEL_V73,
            Self::V75 => qnn_defaults::SKEL_V75,
            Self::V79 => qnn_defaults::SKEL_V79,
            Self::V81 => qnn_defaults::SKEL_V81,
        }
    }

    pub fn required_shared_libs(self) -> [&'static str; 4] {
        [
            qnn_defaults::LIB_QNN_HTP,
            qnn_defaults::LIB_QNN_HTP_PREPARE,
            qnn_defaults::LIB_QNN_SYSTEM,
            self.stub_library(),
        ]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SnapdragonSoc {
    Sm8550,
    Sm8650,
    Sm8750,
    GenericCpuFallback,
}

impl Default for SnapdragonSoc {
    fn default() -> Self {
        Self::Sm8650
    }
}

impl SnapdragonSoc {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sm8550 => qnn_defaults::SOC_SM8550,
            Self::Sm8650 => qnn_defaults::SOC_SM8650,
            Self::Sm8750 => qnn_defaults::SOC_SM8750,
            Self::GenericCpuFallback => qnn_defaults::SOC_CPU_FALLBACK,
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "sm8550" | "sd8gen2" | "8gen2" | "v73" => Some(Self::Sm8550),
            "sm8650" | "sd8gen3" | "8gen3" | "v75" => Some(Self::Sm8650),
            "sm8750" | "sd8elite" | "8elite" | "v79" => Some(Self::Sm8750),
            "cpu" | "cpu-fallback" | "generic" | "generic-cpu-fallback" => {
                Some(Self::GenericCpuFallback)
            }
            _ => None,
        }
    }

    pub fn htp_arch(self) -> Option<HexagonHtpArch> {
        match self {
            Self::Sm8550 => Some(HexagonHtpArch::V73),
            Self::Sm8650 => Some(HexagonHtpArch::V75),
            Self::Sm8750 => Some(HexagonHtpArch::V79),
            Self::GenericCpuFallback => None,
        }
    }

    pub fn uses_hexagon_htp(self) -> bool {
        self.htp_arch().is_some()
    }

    pub fn required_shared_libs(self) -> Vec<&'static str> {
        match self.htp_arch() {
            Some(arch) => arch.required_shared_libs().to_vec(),
            None => Vec::new(),
        }
    }

    pub fn context_binary_path(self, model_dir: &str, model_stem: &str) -> PathBuf {
        match self.htp_arch() {
            Some(arch) => context_binary_path_for_arch(model_dir, model_stem, arch),
            None => PathBuf::from(model_dir)
                .join(qnn_defaults::CPU_SUBDIR)
                .join(format!("{model_stem}.{}", qnn_defaults::ONNX_EXT)),
        }
    }

    pub fn latency_multiplier(self) -> f32 {
        match self {
            Self::Sm8750 => qnn_defaults::LATENCY_MULT_SM8750,
            Self::Sm8650 => qnn_defaults::LATENCY_MULT_SM8650,
            Self::Sm8550 => qnn_defaults::LATENCY_MULT_SM8550,
            Self::GenericCpuFallback => qnn_defaults::LATENCY_MULT_CPU_FALLBACK,
        }
    }
}

pub fn context_binary_path_for_arch(
    model_dir: &str,
    model_stem: &str,
    arch: HexagonHtpArch,
) -> PathBuf {
    PathBuf::from(model_dir)
        .join(qnn_defaults::QNN_SUBDIR)
        .join(format!(
            "{model_stem}.{}.{}",
            arch.as_str(),
            qnn_defaults::CONTEXT_BIN_EXT
        ))
}

pub fn thermal_chunk_window_ms(base_ms: u32, thermal: ThermalStatus) -> u32 {
    let clamped = base_ms.clamp(
        qnn_defaults::MIN_CHUNK_WINDOW_MS,
        qnn_defaults::MAX_CHUNK_WINDOW_MS,
    );
    match thermal {
        ThermalStatus::Nominal => clamped,
        ThermalStatus::Fair => clamped
            .saturating_add(qnn_defaults::THERMAL_FAIR_ADD_MS)
            .clamp(
                qnn_defaults::MIN_CHUNK_WINDOW_MS,
                qnn_defaults::MAX_CHUNK_WINDOW_MS,
            ),
        ThermalStatus::Serious => clamped
            .saturating_add(qnn_defaults::THERMAL_SERIOUS_ADD_MS)
            .clamp(
                qnn_defaults::MIN_CHUNK_WINDOW_MS,
                qnn_defaults::MAX_CHUNK_WINDOW_MS,
            ),
        ThermalStatus::Critical => qnn_defaults::MAX_CHUNK_WINDOW_MS,
    }
}

#[derive(Clone, Debug)]
pub struct QnnExecutionContext {
    soc: SnapdragonSoc,
    arch_override: Option<HexagonHtpArch>,
    model_dir: String,
    base_chunk_window_ms: u32,
}

impl QnnExecutionContext {
    pub fn new(soc: SnapdragonSoc, model_dir: impl Into<String>, base_chunk_window_ms: u32) -> Self {
        Self {
            soc,
            arch_override: None,
            model_dir: model_dir.into(),
            base_chunk_window_ms: base_chunk_window_ms.clamp(
                qnn_defaults::MIN_CHUNK_WINDOW_MS,
                qnn_defaults::MAX_CHUNK_WINDOW_MS,
            ),
        }
    }

    pub fn with_arch_override(mut self, arch: HexagonHtpArch) -> Self {
        self.arch_override = Some(arch);
        self
    }

    pub fn soc(&self) -> SnapdragonSoc {
        self.soc
    }

    pub fn model_dir(&self) -> &str {
        &self.model_dir
    }

    pub fn base_chunk_window_ms(&self) -> u32 {
        self.base_chunk_window_ms
    }

    pub fn htp_arch(&self) -> Option<HexagonHtpArch> {
        self.arch_override.or_else(|| self.soc.htp_arch())
    }

    pub fn required_shared_libs(&self) -> Vec<&'static str> {
        match self.htp_arch() {
            Some(arch) => arch.required_shared_libs().to_vec(),
            None => Vec::new(),
        }
    }

    pub fn context_binary_path(&self, model_stem: &str) -> PathBuf {
        match self.htp_arch() {
            Some(arch) => context_binary_path_for_arch(&self.model_dir, model_stem, arch),
            None => self.soc.context_binary_path(&self.model_dir, model_stem),
        }
    }

    pub fn effective_chunk_window_ms(&self, thermal: ThermalStatus) -> u32 {
        thermal_chunk_window_ms(self.base_chunk_window_ms, thermal)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::defaults::models as model_defaults;

    #[test]
    fn soc_maps_to_expected_hexagon_arch_and_shared_libs() {
        let cases = [
            (SnapdragonSoc::Sm8550, HexagonHtpArch::V73, "v73", "libQnnHtpV73Stub.so"),
            (SnapdragonSoc::Sm8650, HexagonHtpArch::V75, "v75", "libQnnHtpV75Stub.so"),
            (SnapdragonSoc::Sm8750, HexagonHtpArch::V79, "v79", "libQnnHtpV79Stub.so"),
        ];

        for (soc, expected_arch, arch_str, expected_stub) in cases {
            assert_eq!(soc.htp_arch(), Some(expected_arch));
            assert_eq!(expected_arch.as_str(), arch_str);
            assert!(soc.uses_hexagon_htp());
            let libs = soc.required_shared_libs();
            assert_eq!(
                libs,
                vec![
                    "libQnnHtp.so",
                    "libQnnHtpPrepare.so",
                    "libQnnSystem.so",
                    expected_stub,
                ]
            );
            let bin = soc.context_binary_path("/opt/models", model_defaults::ZIPFORMER_STEM);
            assert_eq!(
                bin,
                PathBuf::from(format!(
                    "/opt/models/qnn/{}.{}.bin",
                    model_defaults::ZIPFORMER_STEM,
                    arch_str
                ))
            );
        }

        assert_eq!(HexagonHtpArch::V81.as_str(), "v81");
        assert_eq!(HexagonHtpArch::V81.stub_library(), "libQnnHtpV81Stub.so");
        assert_eq!(HexagonHtpArch::V81.skel_library(), "libQnnHtpV81Skel.so");
        let ctx_v81 = QnnExecutionContext::new(SnapdragonSoc::Sm8750, "/opt/models", 800)
            .with_arch_override(HexagonHtpArch::V81);
        assert!(ctx_v81
            .required_shared_libs()
            .contains(&"libQnnHtpV81Stub.so"));
        assert_eq!(
            ctx_v81.context_binary_path(model_defaults::BERGAMOT_STEM),
            PathBuf::from("/opt/models/qnn/bergamot-nmt-int8.v81.bin")
        );
    }

    #[test]
    fn cpu_fallback_uses_onnx_and_no_qnn_stubs() {
        let soc = SnapdragonSoc::GenericCpuFallback;
        assert_eq!(soc.htp_arch(), None);
        assert!(!soc.uses_hexagon_htp());
        assert!(soc.required_shared_libs().is_empty());
        assert_eq!(
            soc.context_binary_path("/opt/models", model_defaults::ZIPFORMER_STEM),
            PathBuf::from("/opt/models/cpu/sherpa-zipformer-int8.onnx")
        );
    }

    #[test]
    fn thermal_chunk_window_widens_within_bounds() {
        assert_eq!(thermal_chunk_window_ms(400, ThermalStatus::Nominal), 600);
        assert_eq!(thermal_chunk_window_ms(800, ThermalStatus::Nominal), 800);
        assert_eq!(thermal_chunk_window_ms(800, ThermalStatus::Fair), 1000);
        assert_eq!(thermal_chunk_window_ms(800, ThermalStatus::Serious), 1200);
        assert_eq!(thermal_chunk_window_ms(800, ThermalStatus::Critical), 1600);
        assert_eq!(thermal_chunk_window_ms(2500, ThermalStatus::Nominal), 1600);
    }
}
