use libretrans_core::pipeline::ThermalStatus;

use crate::defaults;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ArmIsaLevel {
    PortableScalar,
    NeonDotProd,
    Sve2,
    Sme2,
}

impl ArmIsaLevel {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "sme2" | "armv9-sme2" | "armv9_sme2" => Some(Self::Sme2),
            "sve2" | "armv9-sve2" | "armv9_sve2" => Some(Self::Sve2),
            "neon" | "neon-dotprod" | "neon_dotprod" | "dotprod" => Some(Self::NeonDotProd),
            "scalar" | "portable" | "portable-scalar" | "portable_scalar" => {
                Some(Self::PortableScalar)
            }
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sme2 => "armv9-sme2",
            Self::Sve2 => "armv9-sve2",
            Self::NeonDotProd => "armv8-neon-dotprod",
            Self::PortableScalar => "portable-scalar",
        }
    }

    pub fn detect_host() -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            if cfg!(target_feature = "sme2") {
                return Self::Sme2;
            }
            if std::arch::is_aarch64_feature_detected!("sve2") {
                return Self::Sve2;
            }
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                return Self::NeonDotProd;
            }
            Self::PortableScalar
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            Self::PortableScalar
        }
    }

    pub fn resolve(override_isa: Option<Self>) -> Self {
        override_isa.unwrap_or_else(Self::detect_host)
    }

    pub fn fallback_tier(self) -> Option<Self> {
        match self {
            Self::Sme2 => Some(Self::Sve2),
            Self::Sve2 => Some(Self::NeonDotProd),
            Self::NeonDotProd => Some(Self::PortableScalar),
            Self::PortableScalar => None,
        }
    }

    pub fn fallback_chain(self) -> Vec<Self> {
        let mut chain = Vec::with_capacity(4);
        let mut cur = Some(self);
        while let Some(level) = cur {
            chain.push(level);
            cur = level.fallback_tier();
        }
        chain
    }

    pub fn throughput_scale(self) -> f32 {
        match self {
            Self::Sme2 => defaults::isa::SME2_THROUGHPUT_SCALE,
            Self::Sve2 => defaults::isa::SVE2_THROUGHPUT_SCALE,
            Self::NeonDotProd => defaults::isa::NEON_DOTPROD_THROUGHPUT_SCALE,
            Self::PortableScalar => defaults::isa::PORTABLE_SCALAR_THROUGHPUT_SCALE,
        }
    }

    pub fn tile_width_bytes(self) -> usize {
        match self {
            Self::Sme2 => defaults::isa::SME2_TILE_WIDTH_BYTES,
            Self::Sve2 => defaults::isa::SVE2_TILE_WIDTH_BYTES,
            Self::NeonDotProd => defaults::isa::NEON_TILE_WIDTH_BYTES,
            Self::PortableScalar => defaults::isa::SCALAR_TILE_WIDTH_BYTES,
        }
    }

    pub fn select_encoder_kernel(self) -> KleidiMicrokernel {
        KleidiMicrokernel::Qc8wMatmul {
            isa: self,
            tile_bytes: self.tile_width_bytes(),
        }
    }

    pub fn select_decoder_kernel(self) -> KleidiMicrokernel {
        KleidiMicrokernel::Int4PackedGemm {
            isa: self,
            tile_bytes: self.tile_width_bytes(),
        }
    }

    pub fn scale_latency_ms(self, sme2_baseline_ms: u32) -> u32 {
        let ratio = defaults::isa::SME2_THROUGHPUT_SCALE / self.throughput_scale();
        ((sme2_baseline_ms as f32) * ratio).round().max(1.0) as u32
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KleidiMicrokernel {
    Qc8wMatmul { isa: ArmIsaLevel, tile_bytes: usize },
    Int4PackedGemm { isa: ArmIsaLevel, tile_bytes: usize },
}

impl KleidiMicrokernel {
    pub fn name(self) -> &'static str {
        match self {
            Self::Qc8wMatmul { isa, .. } => match isa {
                ArmIsaLevel::Sme2 => "kleidiai_matmul_qc8w_sme2_mopa",
                ArmIsaLevel::Sve2 => "kleidiai_matmul_qc8w_sve2_sdot",
                ArmIsaLevel::NeonDotProd => "kleidiai_matmul_qc8w_neon_sdot",
                ArmIsaLevel::PortableScalar => "kleidiai_matmul_qc8w_scalar",
            },
            Self::Int4PackedGemm { isa, .. } => match isa {
                ArmIsaLevel::Sme2 => "kleidiai_gemm_int4_packed_sme2_mopa",
                ArmIsaLevel::Sve2 => "kleidiai_gemm_int4_packed_sve2",
                ArmIsaLevel::NeonDotProd => "kleidiai_gemm_int4_packed_neon_i8mm",
                ArmIsaLevel::PortableScalar => "kleidiai_gemm_int4_packed_scalar",
            },
        }
    }

    pub fn isa(self) -> ArmIsaLevel {
        match self {
            Self::Qc8wMatmul { isa, .. } | Self::Int4PackedGemm { isa, .. } => isa,
        }
    }

    pub fn tile_bytes(self) -> usize {
        match self {
            Self::Qc8wMatmul { tile_bytes, .. } | Self::Int4PackedGemm { tile_bytes, .. } => {
                tile_bytes
            }
        }
    }

    pub fn execute_dot_qc8w(self, lhs_q8: &[i8], rhs_q8: &[i8], scale: f32) -> f32 {
        let n = lhs_q8.len().min(rhs_q8.len());
        let tile = self.tile_bytes().max(defaults::isa::MIN_TILE_WIDTH_BYTES);
        let mut acc: i64 = 0;
        let mut idx = 0usize;
        while idx < n {
            let end = (idx + tile).min(n);
            let mut tile_acc: i32 = 0;
            for i in idx..end {
                tile_acc += (lhs_q8[i] as i32) * (rhs_q8[i] as i32);
            }
            acc += tile_acc as i64;
            idx = end;
        }
        (acc as f32) * scale
    }

    pub fn execute_int4_packed_dot(
        self,
        lhs_q8: &[i8],
        rhs_packed_i4: &[u8],
        scale: f32,
    ) -> f32 {
        let mut acc: i64 = 0;
        let mut lhs_idx = 0usize;
        for &byte in rhs_packed_i4 {
            if lhs_idx >= lhs_q8.len() {
                break;
            }
            let lo = ((byte & 0x0F) as i32) - defaults::isa::INT4_SIGN_OFFSET;
            acc += (lhs_q8[lhs_idx] as i32 * lo) as i64;
            lhs_idx += 1;
            if lhs_idx >= lhs_q8.len() {
                break;
            }
            let hi = (((byte >> 4) & 0x0F) as i32) - defaults::isa::INT4_SIGN_OFFSET;
            acc += (lhs_q8[lhs_idx] as i32 * hi) as i64;
            lhs_idx += 1;
        }
        (acc as f32) * scale
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThermalDispatchPlan {
    pub isa: ArmIsaLevel,
    pub threads: usize,
    pub tile_bytes: usize,
    pub throttled: bool,
    pub latency_penalty_pct: u32,
}

impl ThermalDispatchPlan {
    pub fn plan(isa: ArmIsaLevel, thermal: ThermalStatus) -> Self {
        let base_tile = isa.tile_width_bytes();
        match thermal {
            ThermalStatus::Nominal => Self {
                isa,
                threads: defaults::isa::NOMINAL_THREADS,
                tile_bytes: base_tile,
                throttled: false,
                latency_penalty_pct: defaults::isa::THERMAL_NOMINAL_PENALTY_PCT,
            },
            ThermalStatus::Fair => Self {
                isa,
                threads: defaults::isa::FAIR_THREADS,
                tile_bytes: base_tile,
                throttled: false,
                latency_penalty_pct: defaults::isa::THERMAL_FAIR_PENALTY_PCT,
            },
            ThermalStatus::Serious => Self {
                isa,
                threads: defaults::isa::SERIOUS_THREADS,
                tile_bytes: (base_tile / defaults::isa::SERIOUS_TILE_DIVISOR)
                    .max(defaults::isa::MIN_TILE_WIDTH_BYTES),
                throttled: true,
                latency_penalty_pct: defaults::isa::THERMAL_SERIOUS_PENALTY_PCT,
            },
            ThermalStatus::Critical => Self {
                isa,
                threads: defaults::isa::CRITICAL_THREADS,
                tile_bytes: (base_tile / defaults::isa::CRITICAL_TILE_DIVISOR)
                    .max(defaults::isa::MIN_TILE_WIDTH_BYTES),
                throttled: true,
                latency_penalty_pct: defaults::isa::THERMAL_CRITICAL_PENALTY_PCT,
            },
        }
    }

    pub fn apply_latency_penalty(&self, base_ms: u32) -> u32 {
        base_ms.saturating_add(base_ms.saturating_mul(self.latency_penalty_pct) / 100)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isa_fallback_chain_orders_from_sme2_to_scalar() {
        let chain = ArmIsaLevel::Sme2.fallback_chain();
        assert_eq!(
            chain,
            vec![
                ArmIsaLevel::Sme2,
                ArmIsaLevel::Sve2,
                ArmIsaLevel::NeonDotProd,
                ArmIsaLevel::PortableScalar,
            ]
        );
        assert!(ArmIsaLevel::Sme2.throughput_scale() > ArmIsaLevel::Sve2.throughput_scale());
        assert!(ArmIsaLevel::Sve2.throughput_scale() > ArmIsaLevel::NeonDotProd.throughput_scale());
        assert!(
            ArmIsaLevel::NeonDotProd.throughput_scale()
                > ArmIsaLevel::PortableScalar.throughput_scale()
        );
    }

    #[test]
    fn kleidi_microkernel_dispatch_and_dot_products_match_across_tiers() {
        let lhs: Vec<i8> = (0..64).map(|i| (i as i8) - 32).collect();
        let rhs: Vec<i8> = (0..64).map(|i| ((i * 3) as i8) % 17).collect();
        let packed: Vec<u8> = (0..32).map(|i| ((i as u8 & 0x0F) << 4) | ((i as u8 + 3) & 0x0F)).collect();

        let sme2_enc = ArmIsaLevel::Sme2.select_encoder_kernel();
        let sve2_enc = ArmIsaLevel::Sve2.select_encoder_kernel();
        let neon_enc = ArmIsaLevel::NeonDotProd.select_encoder_kernel();
        let scalar_enc = ArmIsaLevel::PortableScalar.select_encoder_kernel();

        assert_eq!(sme2_enc.name(), "kleidiai_matmul_qc8w_sme2_mopa");
        assert_eq!(sve2_enc.name(), "kleidiai_matmul_qc8w_sve2_sdot");
        assert_eq!(neon_enc.name(), "kleidiai_matmul_qc8w_neon_sdot");
        assert_eq!(scalar_enc.name(), "kleidiai_matmul_qc8w_scalar");

        let ref_qc8w = scalar_enc.execute_dot_qc8w(&lhs, &rhs, 0.01);
        assert!((sme2_enc.execute_dot_qc8w(&lhs, &rhs, 0.01) - ref_qc8w).abs() < 1e-5);
        assert!((sve2_enc.execute_dot_qc8w(&lhs, &rhs, 0.01) - ref_qc8w).abs() < 1e-5);
        assert!((neon_enc.execute_dot_qc8w(&lhs, &rhs, 0.01) - ref_qc8w).abs() < 1e-5);

        let sme2_dec = ArmIsaLevel::Sme2.select_decoder_kernel();
        let scalar_dec = ArmIsaLevel::PortableScalar.select_decoder_kernel();
        assert_eq!(sme2_dec.name(), "kleidiai_gemm_int4_packed_sme2_mopa");
        assert_eq!(scalar_dec.name(), "kleidiai_gemm_int4_packed_scalar");

        let ref_i4 = scalar_dec.execute_int4_packed_dot(&lhs, &packed, 0.02);
        assert!((sme2_dec.execute_int4_packed_dot(&lhs, &packed, 0.02) - ref_i4).abs() < 1e-5);
    }

    #[test]
    fn thermal_plan_scales_down_threads_and_tile_bytes() {
        let nom = ThermalDispatchPlan::plan(ArmIsaLevel::Sme2, ThermalStatus::Nominal);
        let ser = ThermalDispatchPlan::plan(ArmIsaLevel::Sme2, ThermalStatus::Serious);
        let crit = ThermalDispatchPlan::plan(ArmIsaLevel::Sme2, ThermalStatus::Critical);

        assert!(!nom.throttled);
        assert!(ser.throttled);
        assert!(crit.throttled);
        assert!(nom.threads > ser.threads);
        assert!(ser.threads > crit.threads);
        assert!(nom.tile_bytes > ser.tile_bytes);
        assert!(ser.tile_bytes > crit.tile_bytes);
        assert!(crit.apply_latency_penalty(100) > ser.apply_latency_penalty(100));
    }

    #[test]
    fn isa_parse_and_latency_scaling() {
        assert_eq!(ArmIsaLevel::parse("sme2"), Some(ArmIsaLevel::Sme2));
        assert_eq!(ArmIsaLevel::parse("SVE2"), Some(ArmIsaLevel::Sve2));
        assert_eq!(ArmIsaLevel::parse("neon"), Some(ArmIsaLevel::NeonDotProd));
        assert_eq!(ArmIsaLevel::parse("scalar"), Some(ArmIsaLevel::PortableScalar));
        assert_eq!(ArmIsaLevel::parse("unknown"), None);

        let sme2_ms = ArmIsaLevel::Sme2.scale_latency_ms(180);
        let sve2_ms = ArmIsaLevel::Sve2.scale_latency_ms(180);
        let neon_ms = ArmIsaLevel::NeonDotProd.scale_latency_ms(180);
        let scalar_ms = ArmIsaLevel::PortableScalar.scale_latency_ms(180);

        assert_eq!(sme2_ms, 180);
        assert!(sve2_ms > sme2_ms);
        assert!(neon_ms > sve2_ms);
        assert!(scalar_ms > neon_ms);
    }
}
