use std::collections::HashMap;
use std::f32::consts::PI;

use libretrans_core::audio::{peak_amplitude, rms_energy};
use libretrans_core::pipeline::PipelineError;
use libretrans_core::types::{MonoF32At16k, MonoF32At24k};

use crate::defaults::voice_clone as vc_defaults;

#[derive(Clone, Debug, PartialEq)]
pub struct VoiceTimbreProfile {
    pub name: String,
    pub pitch_hz: f32,
    pub spectral_centroid_hz: f32,
    pub brightness: f32,
    pub rms_energy: f32,
    pub embedding: [f32; vc_defaults::EMBEDDING_DIM],
    pub reference_duration_ms: u64,
}

#[derive(Clone, Debug)]
pub struct SynthesisOutput {
    pub audio_24k: MonoF32At24k,
    pub timbre_applied: bool,
    pub voice_name: String,
    pub cancelled_early: bool,
}

pub fn enroll_timbre_profile(
    name: &str,
    reference_16k: &MonoF32At16k,
) -> Result<VoiceTimbreProfile, PipelineError> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err(PipelineError::InvalidConfig(
            "voice profile name must not be empty".to_string(),
        ));
    }

    let dur_ms = reference_16k.duration_ms().raw();
    if dur_ms < vc_defaults::MIN_ENROLL_MS {
        return Err(PipelineError::AudioTooShort {
            ms: dur_ms,
            min_ms: vc_defaults::MIN_ENROLL_MS,
        });
    }

    let samples = reference_16k.samples();
    let peak = peak_amplitude(samples);
    if peak < vc_defaults::MIN_PEAK_AMPLITUDE {
        return Err(PipelineError::InvalidConfig(
            "reference voice clip is silent; cannot extract timbre embedding".to_string(),
        ));
    }

    let window_len = samples.len().min(vc_defaults::ANALYSIS_WINDOW_SAMPLES);
    let window = &samples[..window_len];
    let sr = MonoF32At16k::SAMPLE_RATE as f32;

    let pitch_hz = estimate_pitch_autocorr(window, sr);
    let band_energies = compute_band_energies(window, sr);
    let spectral_centroid_hz = compute_spectral_centroid(&band_energies);
    let brightness = ((spectral_centroid_hz - vc_defaults::CENTROID_MIN_HZ)
        / (vc_defaults::CENTROID_MAX_HZ - vc_defaults::CENTROID_MIN_HZ))
        .clamp(0.0, 1.0);
    let rms = rms_energy(window);

    let norm = band_energies
        .iter()
        .map(|&e| e * e)
        .sum::<f32>()
        .sqrt()
        .max(1e-6);
    let mut embedding = [0.0_f32; vc_defaults::EMBEDDING_DIM];
    for (idx, e) in band_energies.iter().enumerate() {
        embedding[idx] = e / norm;
    }

    Ok(VoiceTimbreProfile {
        name: trimmed.to_string(),
        pitch_hz,
        spectral_centroid_hz,
        brightness,
        rms_energy: rms,
        embedding,
        reference_duration_ms: dur_ms,
    })
}

fn estimate_pitch_autocorr(window: &[f32], sr: f32) -> f32 {
    let min_lag = (sr / vc_defaults::PITCH_MAX_HZ).floor() as usize;
    let max_lag = ((sr / vc_defaults::PITCH_MIN_HZ).ceil() as usize).min(window.len() / 2);
    if min_lag == 0 || max_lag <= min_lag {
        return vc_defaults::DEFAULT_PITCH_HZ;
    }

    let mut corrs = Vec::with_capacity(max_lag - min_lag + 1);
    let mut global_max = f32::NEG_INFINITY;
    for lag in min_lag..=max_lag {
        let mut sum = 0.0_f32;
        let limit = window.len() - lag;
        for i in 0..limit {
            sum += window[i] * window[i + lag];
        }
        let norm_corr = sum / limit as f32;
        if norm_corr > global_max {
            global_max = norm_corr;
        }
        corrs.push(norm_corr);
    }

    if global_max <= 0.0 {
        return vc_defaults::DEFAULT_PITCH_HZ;
    }

    let peak_threshold = global_max * vc_defaults::PITCH_PEAK_RATIO;
    let mut best_lag = min_lag;
    let mut found_peak = false;
    for idx in 1..corrs.len().saturating_sub(1) {
        let cur = corrs[idx];
        if cur >= peak_threshold && cur >= corrs[idx - 1] && cur >= corrs[idx + 1] {
            best_lag = min_lag + idx;
            found_peak = true;
            break;
        }
    }

    if !found_peak {
        if let Some((idx, _)) = corrs
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
        {
            best_lag = min_lag + idx;
        }
    }

    (sr / best_lag as f32).clamp(vc_defaults::PITCH_MIN_HZ, vc_defaults::PITCH_MAX_HZ)
}

fn compute_band_energies(window: &[f32], sr: f32) -> [f32; vc_defaults::EMBEDDING_DIM] {
    let mut energies = [0.0_f32; vc_defaults::EMBEDDING_DIM];
    let n = window.len() as f32;
    for (band_idx, &freq) in vc_defaults::BAND_CENTERS_HZ.iter().enumerate() {
        let omega = 2.0 * PI * freq / sr;
        let mut re = 0.0_f32;
        let mut im = 0.0_f32;
        for (i, &sample) in window.iter().enumerate() {
            let phase = omega * i as f32;
            re += sample * phase.cos();
            im -= sample * phase.sin();
        }
        energies[band_idx] = (re * re + im * im).sqrt() / n.max(1.0);
    }
    energies
}

fn compute_spectral_centroid(band_energies: &[f32; vc_defaults::EMBEDDING_DIM]) -> f32 {
    let mut weighted_sum = 0.0_f32;
    let mut total_energy = 0.0_f32;
    for (&freq, &energy) in vc_defaults::BAND_CENTERS_HZ
        .iter()
        .zip(band_energies.iter())
    {
        weighted_sum += freq * energy;
        total_energy += energy;
    }
    if total_energy <= 1e-6 {
        vc_defaults::CENTROID_MIN_HZ
    } else {
        (weighted_sum / total_energy).clamp(
            vc_defaults::CENTROID_MIN_HZ,
            vc_defaults::CENTROID_MAX_HZ,
        )
    }
}

pub struct VoiceCloneTts {
    voice_clone_enabled: bool,
    profiles: HashMap<String, VoiceTimbreProfile>,
    cancelled: bool,
}

impl VoiceCloneTts {
    pub fn new(voice_clone_enabled: bool) -> Self {
        Self {
            voice_clone_enabled,
            profiles: HashMap::new(),
            cancelled: false,
        }
    }

    pub fn voice_clone_enabled(&self) -> bool {
        self.voice_clone_enabled
    }

    pub fn enroll(
        &mut self,
        name: &str,
        reference_16k: &MonoF32At16k,
    ) -> Result<VoiceTimbreProfile, PipelineError> {
        let profile = enroll_timbre_profile(name, reference_16k)?;
        self.profiles.insert(profile.name.clone(), profile.clone());
        Ok(profile)
    }

    pub fn profile(&self, name: &str) -> Option<&VoiceTimbreProfile> {
        self.profiles.get(name)
    }

    pub fn cancel(&mut self) {
        self.cancelled = true;
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled
    }

    pub fn clear_cancel(&mut self) {
        self.cancelled = false;
    }

    pub fn reset(&mut self) {
        self.cancelled = false;
    }

    pub fn synthesize_clauses(
        &mut self,
        clauses: &[String],
        requested_voice: Option<&str>,
    ) -> SynthesisOutput {
        let voice_name = requested_voice
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .unwrap_or(vc_defaults::DEFAULT_VOICE_NAME)
            .to_string();

        let matched_profile = if self.voice_clone_enabled {
            self.profiles.get(&voice_name).cloned()
        } else {
            None
        };

        let (base_pitch, brightness, harmonic_weights) = match &matched_profile {
            Some(p) => (
                p.pitch_hz,
                p.brightness,
                [
                    1.0,
                    vc_defaults::HARMONIC_2_GAIN + 0.35 * p.embedding[1],
                    vc_defaults::HARMONIC_3_GAIN + 0.30 * p.embedding[2],
                ],
            ),
            None => (
                vc_defaults::DEFAULT_PITCH_HZ,
                vc_defaults::DEFAULT_BRIGHTNESS,
                [
                    1.0,
                    vc_defaults::HARMONIC_2_GAIN,
                    vc_defaults::HARMONIC_3_GAIN,
                ],
            ),
        };

        let mut samples_24k = Vec::new();
        let mut cancelled_early = false;
        let sr = MonoF32At24k::SAMPLE_RATE as f32;
        let h_sum = harmonic_weights[0] + harmonic_weights[1] + harmonic_weights[2];

        for (idx, clause) in clauses.iter().enumerate() {
            if self.cancelled {
                cancelled_early = true;
                break;
            }
            let words = clause.split_whitespace().count().max(1) as u32;
            let dur_ms = (words * vc_defaults::MS_PER_WORD)
                .clamp(vc_defaults::MIN_CLAUSE_MS, vc_defaults::MAX_CLAUSE_MS);
            let n = (MonoF32At24k::SAMPLE_RATE as u64 * dur_ms as u64 / 1000) as usize;
            let f0 = base_pitch + (idx as f32) * vc_defaults::CLAUSE_PITCH_STEP_HZ;
            let bright_boost = 0.75 + 0.50 * brightness;

            for i in 0..n {
                let t = i as f32 / sr;
                let s1 = harmonic_weights[0] * (2.0 * PI * f0 * t).sin();
                let s2 = harmonic_weights[1] * bright_boost * (2.0 * PI * 2.0 * f0 * t).sin();
                let s3 = harmonic_weights[2] * bright_boost * (2.0 * PI * 3.0 * f0 * t).sin();
                let v = ((s1 + s2 + s3) / h_sum) * vc_defaults::BASE_SYNTH_AMPLITUDE;
                samples_24k.push(v.clamp(-1.0, 1.0));
            }
        }

        SynthesisOutput {
            audio_24k: MonoF32At24k::new(samples_24k),
            timbre_applied: matched_profile.is_some(),
            voice_name,
            cancelled_early,
        }
    }
}
