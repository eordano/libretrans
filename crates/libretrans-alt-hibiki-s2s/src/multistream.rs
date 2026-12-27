use libretrans_core::pipeline::{PipelineError, ThermalStatus};

use crate::codec::{Fp16PrecisionGuard, RvqFrame};
use crate::defaults;

pub fn clamp_cfg_scale(cfg_scale: f32) -> f32 {
    if !cfg_scale.is_finite() {
        return defaults::DEFAULT_CFG_SCALE;
    }
    cfg_scale.clamp(defaults::MIN_CFG_SCALE, defaults::MAX_CFG_SCALE)
}

pub fn validate_cfg_scale(cfg_scale: f32) -> Result<f32, PipelineError> {
    if !cfg_scale.is_finite()
        || cfg_scale < defaults::MIN_CFG_SCALE
        || cfg_scale > defaults::MAX_CFG_SCALE
    {
        return Err(PipelineError::InvalidConfig(format!(
            "cfg_scale {cfg_scale} must be finite and within {}..={}",
            defaults::MIN_CFG_SCALE,
            defaults::MAX_CFG_SCALE
        )));
    }
    Ok(cfg_scale)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DelayScheduler {
    base_delay_frames: usize,
    effective_delay_frames: usize,
}

impl DelayScheduler {
    pub fn new(base_delay_frames: usize) -> Self {
        let clamped = base_delay_frames.clamp(defaults::MIN_DELAY_FRAMES, defaults::MAX_DELAY_FRAMES);
        Self {
            base_delay_frames: clamped,
            effective_delay_frames: clamped,
        }
    }

    pub fn base_delay_frames(&self) -> usize {
        self.base_delay_frames
    }

    pub fn effective_delay_frames(&self) -> usize {
        self.effective_delay_frames
    }

    pub fn compute_for_thermal(&self, thermal: ThermalStatus) -> usize {
        let extra = match thermal {
            ThermalStatus::Nominal => 0,
            ThermalStatus::Fair => defaults::THERMAL_FAIR_EXTRA_DELAY_FRAMES,
            ThermalStatus::Serious => defaults::THERMAL_SERIOUS_EXTRA_DELAY_FRAMES,
            ThermalStatus::Critical => defaults::THERMAL_CRITICAL_EXTRA_DELAY_FRAMES,
        };
        (self.base_delay_frames + extra).min(defaults::MAX_DELAY_FRAMES)
    }

    pub fn update_thermal(&mut self, thermal: ThermalStatus) -> usize {
        self.effective_delay_frames = self.compute_for_thermal(thermal);
        self.effective_delay_frames
    }

    pub fn should_emit_target(&self, frame_idx: u64) -> bool {
        (frame_idx as usize) >= self.effective_delay_frames
    }

    pub fn delay_ms(&self, frame_rate_hz: f32) -> u64 {
        ((self.effective_delay_frames as f32) * 1000.0 / frame_rate_hz).round() as u64
    }

    pub fn reset(&mut self) {
        self.effective_delay_frames = self.base_delay_frames;
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MultistreamFrame {
    pub frame_idx: u64,
    pub src_tokens: Vec<u16>,
    pub text_token: Option<String>,
    pub tgt_rvq_tokens: Vec<u16>,
}

#[derive(Clone, Debug)]
pub struct MultistreamDecoder {
    rvq_codebooks: usize,
    cfg_scale: f32,
    scheduler: DelayScheduler,
    frame_counter: u64,
    backbone_state_i8: Vec<i8>,
}

impl MultistreamDecoder {
    pub fn new(rvq_codebooks: usize, cfg_scale: f32, delay_frames: usize) -> Self {
        let codebooks =
            rvq_codebooks.clamp(defaults::MIN_RVQ_CODEBOOKS, defaults::MAX_RVQ_CODEBOOKS);
        Self {
            rvq_codebooks: codebooks,
            cfg_scale: clamp_cfg_scale(cfg_scale),
            scheduler: DelayScheduler::new(delay_frames),
            frame_counter: 0,
            backbone_state_i8: vec![0_i8; codebooks],
        }
    }

    pub fn cfg_scale(&self) -> f32 {
        self.cfg_scale
    }

    pub fn set_cfg_scale(&mut self, cfg_scale: f32) -> Result<(), PipelineError> {
        self.cfg_scale = validate_cfg_scale(cfg_scale)?;
        Ok(())
    }

    pub fn set_cfg_scale_clamped(&mut self, cfg_scale: f32) -> f32 {
        self.cfg_scale = clamp_cfg_scale(cfg_scale);
        self.cfg_scale
    }

    pub fn scheduler(&self) -> &DelayScheduler {
        &self.scheduler
    }

    pub fn update_thermal(&mut self, thermal: ThermalStatus) -> usize {
        self.scheduler.update_thermal(thermal)
    }

    pub fn prosody_preservation_weight(&self) -> f32 {
        let span = defaults::MAX_CFG_SCALE - defaults::MIN_CFG_SCALE;
        let t = ((self.cfg_scale - defaults::MIN_CFG_SCALE) / span).clamp(0.0, 1.0);
        defaults::CFG_PROSODY_AT_MIN + t * (defaults::CFG_PROSODY_AT_MAX - defaults::CFG_PROSODY_AT_MIN)
    }

    pub fn linguistic_guidance_weight(&self) -> f32 {
        let span = defaults::MAX_CFG_SCALE - defaults::MIN_CFG_SCALE;
        let t = ((self.cfg_scale - defaults::MIN_CFG_SCALE) / span).clamp(0.0, 1.0);
        defaults::CFG_LINGUISTIC_AT_MIN
            + t * (defaults::CFG_LINGUISTIC_AT_MAX - defaults::CFG_LINGUISTIC_AT_MIN)
    }

    pub fn step(
        &mut self,
        src_frame: &RvqFrame,
        inner_monologue_token: Option<String>,
    ) -> MultistreamFrame {
        let frame_idx = self.frame_counter;
        self.frame_counter += 1;

        for (i, &tok) in src_frame.tokens.iter().take(self.rvq_codebooks).enumerate() {
            let centered = (tok as f32) / (defaults::RVQ_CODEBOOK_SIZE as f32) - 0.5;
            self.backbone_state_i8[i] = Fp16PrecisionGuard::quantize_int8_symmetric(centered, 0.5);
        }

        if !self.scheduler.should_emit_target(frame_idx) {
            return MultistreamFrame {
                frame_idx,
                src_tokens: src_frame.tokens.clone(),
                text_token: None,
                tgt_rvq_tokens: vec![defaults::SILENCE_TOKEN; self.rvq_codebooks],
            };
        }

        let tgt_rvq_tokens = self.synthesize_target_tokens(
            src_frame,
            inner_monologue_token.as_deref(),
            frame_idx,
        );

        MultistreamFrame {
            frame_idx,
            src_tokens: src_frame.tokens.clone(),
            text_token: inner_monologue_token,
            tgt_rvq_tokens,
        }
    }

    pub fn step_tail(
        &mut self,
        last_src_frame: &RvqFrame,
        inner_monologue_token: Option<String>,
    ) -> MultistreamFrame {
        let frame_idx = self.frame_counter;
        self.frame_counter += 1;
        let tgt_rvq_tokens = self.synthesize_target_tokens(
            last_src_frame,
            inner_monologue_token.as_deref(),
            frame_idx,
        );
        MultistreamFrame {
            frame_idx,
            src_tokens: vec![defaults::SILENCE_TOKEN; self.rvq_codebooks],
            text_token: inner_monologue_token,
            tgt_rvq_tokens,
        }
    }

    fn synthesize_target_tokens(
        &self,
        src_frame: &RvqFrame,
        text_token: Option<&str>,
        frame_idx: u64,
    ) -> Vec<u16> {
        let mut out = Vec::with_capacity(self.rvq_codebooks);
        let prosody_w = self.prosody_preservation_weight();
        let ling_w = self.linguistic_guidance_weight();
        let text_hash: u32 = text_token
            .unwrap_or("")
            .bytes()
            .fold(17_u32, |acc, b| acc.wrapping_mul(31).wrapping_add(b as u32));

        let src_t0 = src_frame
            .tokens
            .first()
            .copied()
            .unwrap_or(defaults::SILENCE_TOKEN);
        let src_rms_q = src_t0 & (defaults::ENERGY_LEVELS - 1);
        let active = src_frame.voiced || text_token.is_some();
        let min_active_q = (defaults::MIN_VOICED_RMS * (defaults::ENERGY_LEVELS - 1) as f32).ceil()
            as u16
            + 32;
        let guided_q = if active {
            src_rms_q.max(min_active_q).min(defaults::ENERGY_LEVELS - 1)
        } else {
            0
        };
        let tgt_t0 = if active {
            defaults::ENERGY_LEVELS | guided_q
        } else {
            defaults::SILENCE_TOKEN
        };
        out.push(tgt_t0);

        for cb in 1..self.rvq_codebooks {
            let src_tok = src_frame
                .tokens
                .get(cb)
                .copied()
                .unwrap_or(defaults::SILENCE_TOKEN);
            let ling_target = ((text_hash
                .wrapping_add((cb as u32) * 193)
                .wrapping_add((frame_idx as u32) * 37))
                % defaults::RVQ_CODEBOOK_SIZE as u32) as f32;
            let state_bias = (self.backbone_state_i8[cb] as f32) * 2.0;
            let blended = (src_tok as f32) * prosody_w
                + (ling_target * ling_w + state_bias) * (1.0 - prosody_w);
            let clamped = blended
                .round()
                .clamp(0.0, (defaults::RVQ_CODEBOOK_SIZE - 1) as f32) as u16;
            out.push(clamped);
        }
        out
    }

    pub fn reset(&mut self) {
        self.frame_counter = 0;
        self.scheduler.reset();
        for s in &mut self.backbone_state_i8 {
            *s = 0;
        }
    }
}
