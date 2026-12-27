use libretrans_core::pipeline::{
    AcceleratorTarget, PipelineError, QuantizationProfile, ThermalStatus,
};

use crate::defaults::litert as cfg_defaults;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LiteRtBackend {
    MediaTekNeuroPilot,
    QualcommQnnDelegate,
    GpuDelegate,
    CpuXnnpack,
}

impl LiteRtBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::MediaTekNeuroPilot => "mediatek_neuropilot",
            Self::QualcommQnnDelegate => "qualcomm_qnn_delegate",
            Self::GpuDelegate => "gpu_delegate",
            Self::CpuXnnpack => "cpu_xnnpack",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, PipelineError> {
        let norm = raw.trim().to_ascii_lowercase();
        if cfg_defaults::FORBIDDEN_DELEGATES.contains(&norm.as_str()) {
            return Err(PipelineError::InvalidConfig(format!(
                "deprecated Android NNAPI delegate '{raw}' is forbidden; use LiteRT CompiledModel AOT"
            )));
        }
        match norm.as_str() {
            "neuropilot" | "mediatek" | "mediatek_neuropilot" | "mtk" => {
                Ok(Self::MediaTekNeuroPilot)
            }
            "qnn" | "qualcomm" | "qualcomm_qnn_delegate" => Ok(Self::QualcommQnnDelegate),
            "gpu" | "gpu_delegate" | "opencl" | "vulkan" => Ok(Self::GpuDelegate),
            "cpu" | "xnnpack" | "cpu_xnnpack" => Ok(Self::CpuXnnpack),
            _ => Err(PipelineError::InvalidConfig(format!(
                "unknown LiteRT backend '{raw}'"
            ))),
        }
    }

    pub fn uses_deprecated_nnapi(self) -> bool {
        false
    }

    pub fn accelerator_target(self) -> AcceleratorTarget {
        match self {
            Self::MediaTekNeuroPilot => AcceleratorTarget::MediaTekNeuroPilot,
            Self::QualcommQnnDelegate => AcceleratorTarget::QualcommHexagonHtp,
            Self::GpuDelegate => AcceleratorTarget::CudaGpu,
            Self::CpuXnnpack => AcceleratorTarget::CpuPortable,
        }
    }

    pub fn fallback_chain(self) -> Vec<Self> {
        match self {
            Self::MediaTekNeuroPilot => {
                vec![Self::MediaTekNeuroPilot, Self::GpuDelegate, Self::CpuXnnpack]
            }
            Self::QualcommQnnDelegate => {
                vec![Self::QualcommQnnDelegate, Self::GpuDelegate, Self::CpuXnnpack]
            }
            Self::GpuDelegate => vec![Self::GpuDelegate, Self::CpuXnnpack],
            Self::CpuXnnpack => vec![Self::CpuXnnpack],
        }
    }

    pub fn thermal_fallback(self) -> Self {
        match self {
            Self::MediaTekNeuroPilot | Self::QualcommQnnDelegate => Self::CpuXnnpack,
            Self::GpuDelegate => Self::CpuXnnpack,
            Self::CpuXnnpack => Self::CpuXnnpack,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DimensityTier {
    Dimensity8300,
    Dimensity9300,
    Dimensity9400,
}

impl DimensityTier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dimensity8300 => "dimensity_8300",
            Self::Dimensity9300 => "dimensity_9300",
            Self::Dimensity9400 => "dimensity_9400",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "8300" | "dimensity8300" | "dimensity_8300" | "mt6897" => Some(Self::Dimensity8300),
            "9300" | "dimensity9300" | "dimensity_9300" | "mt6989" => Some(Self::Dimensity9300),
            "9400" | "dimensity9400" | "dimensity_9400" | "mt6991" => Some(Self::Dimensity9400),
            _ => None,
        }
    }

    pub fn aot_target_soc(self) -> &'static str {
        match self {
            Self::Dimensity8300 => cfg_defaults::D8300_SOC,
            Self::Dimensity9300 => cfg_defaults::D9300_SOC,
            Self::Dimensity9400 => cfg_defaults::D9400_SOC,
        }
    }

    pub fn npu_generation(self) -> &'static str {
        match self {
            Self::Dimensity8300 => cfg_defaults::D8300_NPU,
            Self::Dimensity9300 => cfg_defaults::D9300_NPU,
            Self::Dimensity9400 => cfg_defaults::D9400_NPU,
        }
    }

    pub fn int4_tops(self) -> f32 {
        match self {
            Self::Dimensity8300 => cfg_defaults::D8300_TOPS,
            Self::Dimensity9300 => cfg_defaults::D9300_TOPS,
            Self::Dimensity9400 => cfg_defaults::D9400_TOPS,
        }
    }

    pub fn latency_scale(self) -> f32 {
        match self {
            Self::Dimensity8300 => cfg_defaults::D8300_LATENCY_SCALE,
            Self::Dimensity9300 => cfg_defaults::D9300_LATENCY_SCALE,
            Self::Dimensity9400 => cfg_defaults::D9400_LATENCY_SCALE,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AHardwareBufferDescriptor {
    pub handle_id: u64,
    pub byte_size: usize,
    pub format: &'static str,
    pub usage_flags: u64,
    pub zero_copy: bool,
}

impl AHardwareBufferDescriptor {
    pub fn allocate(handle_id: u64, byte_size: usize, zero_copy: bool) -> Self {
        let usage_flags = if zero_copy {
            cfg_defaults::AHWB_USAGE_NPU_ZERO_COPY
        } else {
            cfg_defaults::AHWB_USAGE_CPU_WRITE_OFTEN
        };
        Self {
            handle_id,
            byte_size,
            format: cfg_defaults::AHWB_FORMAT_BLOB,
            usage_flags,
            zero_copy,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AotCompiledModel {
    pub model_id: String,
    pub backend: LiteRtBackend,
    pub dimensity_tier: Option<DimensityTier>,
    pub aot_artifact_path: String,
    pub quantization: QuantizationProfile,
    pub input_buffer: AHardwareBufferDescriptor,
    pub output_buffer: AHardwareBufferDescriptor,
    pub uses_nnapi: bool,
    pub fallback_chain: Vec<LiteRtBackend>,
}

impl AotCompiledModel {
    pub fn compile_aot(
        model_id: impl Into<String>,
        backend: LiteRtBackend,
        dimensity_tier: DimensityTier,
        aot_cache_dir: &str,
        quantization: QuantizationProfile,
        input_bytes: usize,
        output_bytes: usize,
        handle_slot: u64,
    ) -> Result<Self, PipelineError> {
        let model_id = model_id.into();
        if model_id.trim().is_empty() {
            return Err(PipelineError::InvalidConfig(
                "AOT model_id must not be empty".to_string(),
            ));
        }
        if aot_cache_dir.trim().is_empty() {
            return Err(PipelineError::InvalidConfig(
                "aot_cache_dir must not be empty".to_string(),
            ));
        }

        let sanitized = model_id.replace(['/', ' '], "_");
        let target_tag = match backend {
            LiteRtBackend::MediaTekNeuroPilot => dimensity_tier.aot_target_soc(),
            LiteRtBackend::QualcommQnnDelegate => "qnn_htp",
            LiteRtBackend::GpuDelegate => "gpu_cl",
            LiteRtBackend::CpuXnnpack => "xnnpack_arm64",
        };
        let aot_artifact_path = format!(
            "{}/{}_{}.litert_aot",
            aot_cache_dir.trim_end_matches('/'),
            sanitized,
            target_tag
        );
        let zero_copy = !matches!(backend, LiteRtBackend::CpuXnnpack);
        let base_handle = cfg_defaults::AOT_HANDLE_SEED.wrapping_add(handle_slot * 2);
        let model = Self {
            model_id,
            backend,
            dimensity_tier: matches!(backend, LiteRtBackend::MediaTekNeuroPilot)
                .then_some(dimensity_tier),
            aot_artifact_path,
            quantization,
            input_buffer: AHardwareBufferDescriptor::allocate(base_handle, input_bytes, zero_copy),
            output_buffer: AHardwareBufferDescriptor::allocate(
                base_handle.wrapping_add(1),
                output_bytes,
                zero_copy,
            ),
            uses_nnapi: backend.uses_deprecated_nnapi(),
            fallback_chain: backend.fallback_chain(),
        };
        model.verify_no_nnapi()?;
        Ok(model)
    }

    pub fn verify_no_nnapi(&self) -> Result<(), PipelineError> {
        if self.uses_nnapi || self.backend.uses_deprecated_nnapi() {
            return Err(PipelineError::InvalidConfig(
                "deprecated Android NNAPI execution is prohibited".to_string(),
            ));
        }
        if self.fallback_chain.iter().any(|b| b.uses_deprecated_nnapi()) {
            return Err(PipelineError::InvalidConfig(
                "fallback chain must not contain deprecated NNAPI".to_string(),
            ));
        }
        Ok(())
    }

    pub fn active_backend_for_thermal(&self, thermal: ThermalStatus) -> LiteRtBackend {
        match thermal {
            ThermalStatus::Critical => self.backend.thermal_fallback(),
            ThermalStatus::Serious if matches!(self.backend, LiteRtBackend::GpuDelegate) => {
                LiteRtBackend::CpuXnnpack
            }
            _ => self.backend,
        }
    }

    pub fn is_zero_copy_ready(&self) -> bool {
        self.input_buffer.zero_copy
            && self.output_buffer.zero_copy
            && (self.input_buffer.usage_flags & cfg_defaults::AHWB_USAGE_GPU_DATA_BUFFER) != 0
    }
}
