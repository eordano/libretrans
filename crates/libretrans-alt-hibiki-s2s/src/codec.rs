use std::collections::VecDeque;
use std::f32::consts::TAU;

use libretrans_core::audio::rms_energy;
use libretrans_core::types::{MonoF32At16k, MonoF32At24k};

use crate::defaults;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Fp16PrecisionGuard {
    pub clamped_overflows: u64,
    pub flushed_subnormals: u64,
    pub sanitized_non_finite: u64,
}

impl Fp16PrecisionGuard {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn quantize(&mut self, value: f32) -> f32 {
        if !value.is_finite() {
            self.sanitized_non_finite += 1;
            return 0.0;
        }
        let abs_v = value.abs();
        if abs_v == 0.0 {
            return 0.0;
        }
        if abs_v > defaults::FP16_MAX_ABS {
            self.clamped_overflows += 1;
            return value.signum() * defaults::FP16_MAX_ABS;
        }
        if abs_v < defaults::FP16_MIN_NORMAL {
            self.flushed_subnormals += 1;
            return 0.0;
        }
        let exp = abs_v.log2().floor();
        let scale = 2.0_f32.powf(exp);
        let mantissa = abs_v / scale;
        let q_mantissa =
            (mantissa * defaults::FP16_MANTISSA_SCALE).round() / defaults::FP16_MANTISSA_SCALE;
        value.signum() * q_mantissa * scale
    }

    pub fn quantize_int8_symmetric(value: f32, max_abs: f32) -> i8 {
        if !value.is_finite() || !max_abs.is_finite() || max_abs <= 0.0 {
            return 0;
        }
        let normalized = (value / max_abs).clamp(-1.0, 1.0);
        (normalized * defaults::INT8_QUANT_MAX).round() as i8
    }

    pub fn reset(&mut self) {
        self.clamped_overflows = 0;
        self.flushed_subnormals = 0;
        self.sanitized_non_finite = 0;
    }
}

#[derive(Clone, Debug)]
pub struct PitchTracker {
    sample_rate: usize,
    current_pitch_hz: f32,
    initialized: bool,
}

impl Default for PitchTracker {
    fn default() -> Self {
        Self::new(defaults::IN_SAMPLE_RATE)
    }
}

impl PitchTracker {
    pub fn new(sample_rate: usize) -> Self {
        Self {
            sample_rate: sample_rate.max(1),
            current_pitch_hz: defaults::PITCH_DEFAULT_HZ,
            initialized: false,
        }
    }

    pub fn current_pitch_hz(&self) -> f32 {
        self.current_pitch_hz
    }

    pub fn update(&mut self, frame: &[f32], rms: f32) -> f32 {
        if rms < defaults::MIN_VOICED_RMS || frame.len() < 4 {
            return self.current_pitch_hz;
        }
        let sr = self.sample_rate as f32;
        let min_lag = ((sr / defaults::PITCH_MAX_HZ).floor() as usize).max(1);
        let max_lag = ((sr / defaults::PITCH_MIN_HZ).ceil() as usize).min(frame.len() / 2);
        if min_lag >= max_lag {
            return self.current_pitch_hz;
        }

        let mean: f32 = frame.iter().copied().sum::<f32>() / frame.len() as f32;
        let win = frame.len() - max_lag;
        let mut best_lag = min_lag;
        let mut best_corr = -1.0_f32;

        for lag in min_lag..=max_lag {
            let mut num = 0.0_f64;
            let mut e0 = 0.0_f64;
            let mut e1 = 0.0_f64;
            for i in 0..win {
                let a = (frame[i] - mean) as f64;
                let b = (frame[i + lag] - mean) as f64;
                num += a * b;
                e0 += a * a;
                e1 += b * b;
            }
            let denom = (e0 * e1).sqrt();
            if denom > 1e-12 {
                let corr = (num / denom) as f32;
                if corr > best_corr {
                    best_corr = corr;
                    best_lag = lag;
                }
            }
        }

        if best_corr >= defaults::PITCH_AUTOCORR_MIN {
            let raw_pitch = (sr / best_lag as f32).clamp(defaults::PITCH_MIN_HZ, defaults::PITCH_MAX_HZ);
            if !self.initialized {
                self.current_pitch_hz = raw_pitch;
                self.initialized = true;
            } else {
                let alpha = defaults::PITCH_SMOOTHING_ALPHA;
                self.current_pitch_hz =
                    self.current_pitch_hz * (1.0 - alpha) + raw_pitch * alpha;
            }
        }
        self.current_pitch_hz
    }

    pub fn reset(&mut self) {
        self.current_pitch_hz = defaults::PITCH_DEFAULT_HZ;
        self.initialized = false;
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RvqFrame {
    pub frame_idx: u64,
    pub tokens: Vec<u16>,
    pub pitch_hz: f32,
    pub rms_energy: f32,
    pub voiced: bool,
}

#[derive(Clone, Debug)]
pub struct MimiRvqCodec {
    frame_rate_hz: f32,
    rvq_codebooks: usize,
    pitch_tracker: PitchTracker,
    fp16_guard: Fp16PrecisionGuard,
    phase_acc: f32,
}

impl MimiRvqCodec {
    pub fn new(frame_rate_hz: f32, rvq_codebooks: usize) -> Self {
        Self {
            frame_rate_hz,
            rvq_codebooks: rvq_codebooks.clamp(defaults::MIN_RVQ_CODEBOOKS, defaults::MAX_RVQ_CODEBOOKS),
            pitch_tracker: PitchTracker::new(defaults::IN_SAMPLE_RATE),
            fp16_guard: Fp16PrecisionGuard::new(),
            phase_acc: 0.0,
        }
    }

    pub fn frame_rate_hz(&self) -> f32 {
        self.frame_rate_hz
    }

    pub fn rvq_codebooks(&self) -> usize {
        self.rvq_codebooks
    }

    pub fn in_samples_per_frame(&self) -> usize {
        ((defaults::IN_SAMPLE_RATE as f32) / self.frame_rate_hz).round() as usize
    }

    pub fn out_samples_per_frame(&self) -> usize {
        ((defaults::OUT_SAMPLE_RATE as f32) / self.frame_rate_hz).round() as usize
    }

    pub fn fp16_guard(&self) -> &Fp16PrecisionGuard {
        &self.fp16_guard
    }

    pub fn current_pitch_hz(&self) -> f32 {
        self.pitch_tracker.current_pitch_hz()
    }

    pub fn encode_frame(&mut self, frame_idx: u64, samples_16k: &[f32]) -> RvqFrame {
        let frame_len = self.in_samples_per_frame();
        let mut buf = vec![0.0_f32; frame_len];
        let copy_len = samples_16k.len().min(frame_len);
        buf[..copy_len].copy_from_slice(&samples_16k[..copy_len]);

        let raw_rms = rms_energy(&buf);
        let rms = self.fp16_guard.quantize(raw_rms);
        let voiced = rms >= defaults::MIN_VOICED_RMS;
        let pitch_hz = self.pitch_tracker.update(&buf, rms);

        let mut tokens = Vec::with_capacity(self.rvq_codebooks);
        let max_level = (defaults::ENERGY_LEVELS - 1) as f32;
        let q_rms = ((rms / defaults::MAX_ENERGY_RMS).clamp(0.0, 1.0) * max_level).round() as u16;
        let coarse_token = if voiced {
            defaults::ENERGY_LEVELS | q_rms
        } else {
            q_rms
        };
        tokens.push(coarse_token.min(defaults::RVQ_CODEBOOK_SIZE - 1));

        if self.rvq_codebooks > 1 {
            let pitch_span = defaults::PITCH_MAX_HZ - defaults::PITCH_MIN_HZ;
            let pitch_norm = ((pitch_hz - defaults::PITCH_MIN_HZ) / pitch_span).clamp(0.0, 1.0);
            let q_pitch =
                (pitch_norm * (defaults::RVQ_CODEBOOK_SIZE - 1) as f32).round() as u16;
            tokens.push(q_pitch);
        }

        let sr = defaults::IN_SAMPLE_RATE as f32;
        let denom = (rms * frame_len as f32).max(1e-6);
        for cb in 2..self.rvq_codebooks {
            let harmonic_hz = (pitch_hz * cb as f32).min(sr * 0.45);
            let mut re = 0.0_f32;
            let mut im = 0.0_f32;
            for (i, &sample) in buf.iter().enumerate() {
                let angle = TAU * harmonic_hz * (i as f32) / sr;
                re += sample * angle.cos();
                im += sample * angle.sin();
            }
            let mag = (re * re + im * im).sqrt() / denom;
            let guarded_mag = self.fp16_guard.quantize(mag).clamp(0.0, 1.0);
            let tok = (guarded_mag * (defaults::RVQ_CODEBOOK_SIZE - 1) as f32).round() as u16;
            tokens.push(tok);
        }

        RvqFrame {
            frame_idx,
            tokens,
            pitch_hz,
            rms_energy: rms,
            voiced,
        }
    }

    pub fn encode_stream(&mut self, audio: &MonoF32At16k) -> Vec<RvqFrame> {
        let frame_len = self.in_samples_per_frame();
        if audio.is_empty() || frame_len == 0 {
            return Vec::new();
        }
        let mut frames = Vec::new();
        for (idx, chunk) in audio.samples().chunks(frame_len).enumerate() {
            frames.push(self.encode_frame(idx as u64, chunk));
        }
        frames
    }

    pub fn decode_frame(
        &mut self,
        tokens: &[u16],
        prosody_weight: f32,
        source_pitch_hz: f32,
    ) -> Vec<f32> {
        let out_len = self.out_samples_per_frame();
        if out_len == 0 {
            return Vec::new();
        }
        let t0 = tokens.first().copied().unwrap_or(defaults::SILENCE_TOKEN);
        let voiced = (t0 & defaults::ENERGY_LEVELS) != 0;
        let q_rms = t0 & (defaults::ENERGY_LEVELS - 1);
        let max_level = (defaults::ENERGY_LEVELS - 1) as f32;
        let target_rms = self
            .fp16_guard
            .quantize((q_rms as f32 / max_level) * defaults::MAX_ENERGY_RMS);

        if !voiced || target_rms < defaults::MIN_VOICED_RMS {
            return vec![0.0_f32; out_len];
        }

        let decoded_pitch = if let Some(&t1) = tokens.get(1) {
            let norm = t1 as f32 / (defaults::RVQ_CODEBOOK_SIZE - 1) as f32;
            defaults::PITCH_MIN_HZ + norm * (defaults::PITCH_MAX_HZ - defaults::PITCH_MIN_HZ)
        } else {
            defaults::PITCH_DEFAULT_HZ
        };
        let w = prosody_weight.clamp(0.0, 1.0);
        let blended_pitch = (decoded_pitch * (1.0 - w) + source_pitch_hz * w)
            .clamp(defaults::PITCH_MIN_HZ, defaults::PITCH_MAX_HZ);

        let mut harmonic_weights = Vec::with_capacity(tokens.len().saturating_sub(2));
        for (idx, &tok) in tokens.iter().skip(2).enumerate() {
            let norm = tok as f32 / (defaults::RVQ_CODEBOOK_SIZE - 1) as f32;
            let raw_w = (defaults::HARMONIC_BASE_WEIGHT + defaults::HARMONIC_TOKEN_WEIGHT * norm)
                / (defaults::HARMONIC_FALLOFF_BASE + (idx + 1) as f32);
            harmonic_weights.push(self.fp16_guard.quantize(raw_w));
        }

        let sr = defaults::OUT_SAMPLE_RATE as f32;
        let phase_step = TAU * blended_pitch / sr;
        let mut raw = Vec::with_capacity(out_len);
        for _ in 0..out_len {
            let mut s = self.phase_acc.sin();
            for (idx, &hw) in harmonic_weights.iter().enumerate() {
                let harmonic = (idx + 2) as f32;
                s += hw * (self.phase_acc * harmonic).sin();
            }
            raw.push(s);
            self.phase_acc = (self.phase_acc + phase_step) % TAU;
        }

        let raw_rms = rms_energy(&raw);
        if raw_rms <= 1e-6 {
            return vec![0.0_f32; out_len];
        }
        let gain = self.fp16_guard.quantize(target_rms / raw_rms);
        for sample in &mut raw {
            *sample = (*sample * gain).clamp(-1.0, 1.0);
        }
        raw
    }

    pub fn decode_stream(
        &mut self,
        frames: &[Vec<u16>],
        prosody_weight: f32,
        source_pitches: &[f32],
    ) -> MonoF32At24k {
        let mut out = Vec::with_capacity(frames.len() * self.out_samples_per_frame());
        for (idx, tokens) in frames.iter().enumerate() {
            let pitch = source_pitches
                .get(idx)
                .copied()
                .unwrap_or(defaults::PITCH_DEFAULT_HZ);
            let pcm = self.decode_frame(tokens, prosody_weight, pitch);
            out.extend_from_slice(&pcm);
        }
        MonoF32At24k::new(out)
    }

    pub fn reset(&mut self) {
        self.pitch_tracker.reset();
        self.fp16_guard.reset();
        self.phase_acc = 0.0;
    }
}

#[derive(Clone, Debug)]
pub struct RvqRingEntry {
    pub frame_idx: u64,
    pub tokens: Vec<u16>,
    pub source_pitch_hz: f32,
}

#[derive(Clone, Debug)]
pub struct RvqRingBuffer {
    capacity: usize,
    entries: VecDeque<RvqRingEntry>,
}

impl Default for RvqRingBuffer {
    fn default() -> Self {
        Self::new(defaults::RVQ_RING_CAPACITY_FRAMES)
    }
}

impl RvqRingBuffer {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            entries: VecDeque::with_capacity(cap),
        }
    }

    pub fn push(&mut self, frame_idx: u64, tokens: Vec<u16>, source_pitch_hz: f32) {
        if self.entries.len() >= self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back(RvqRingEntry {
            frame_idx,
            tokens,
            source_pitch_hz,
        });
    }

    pub fn pop(&mut self) -> Option<RvqRingEntry> {
        self.entries.pop_front()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn flush_immediate(&mut self) -> usize {
        let dropped = self.entries.len();
        self.entries.clear();
        dropped
    }
}
