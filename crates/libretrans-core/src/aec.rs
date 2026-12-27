use std::f32;

const REF_RING_LEN: usize = 8192;
const REF_RING_MASK: usize = REF_RING_LEN - 1;
const FILTER_TAPS: usize = 256;
const DELAY_DECIM: usize = 4;
const MAX_DELAY_DECIM: usize = 1120;
const PRE_CURSOR_SAMPLES: usize = 48;
const TAIL_HOLD_FRAMES: u32 = 16;

#[derive(Debug, Clone, Copy, Default)]
pub struct AecMetrics {
    pub active: bool,
    pub double_talk: bool,
    pub delay_ms: f32,
    pub erle_db: f32,
    pub residual_gain: f32,
}

pub struct SpeakerEchoCanceller {
    ref_ring: Vec<f32>,
    ref_write_pos: usize,
    ref_total_samples: u64,
    weights: Vec<f32>,
    delay_samples: usize,
    delay_locked: bool,
    frame_counter: u32,
    active_hold_frames: u32,
    nlp_gain: f32,
    far_rms_smooth: f32,
    last_peak_corr: f32,
    fed_since_last_near: usize,
}

impl Default for SpeakerEchoCanceller {
    fn default() -> Self {
        Self::new()
    }
}

impl SpeakerEchoCanceller {
    pub fn new() -> Self {
        Self {
            ref_ring: vec![0.0_f32; REF_RING_LEN],
            ref_write_pos: 0,
            ref_total_samples: 0,
            weights: vec![0.0_f32; FILTER_TAPS],
            delay_samples: 640,
            delay_locked: false,
            frame_counter: 0,
            active_hold_frames: 0,
            nlp_gain: 1.0,
            far_rms_smooth: 0.0,
            last_peak_corr: 0.0,
            fed_since_last_near: 0,
        }
    }

    pub fn reset(&mut self) {
        self.ref_ring.fill(0.0);
        self.ref_write_pos = 0;
        self.ref_total_samples = 0;
        self.weights.fill(0.0);
        self.delay_samples = 640;
        self.delay_locked = false;
        self.frame_counter = 0;
        self.active_hold_frames = 0;
        self.nlp_gain = 1.0;
        self.far_rms_smooth = 0.0;
        self.last_peak_corr = 0.0;
        self.fed_since_last_near = 0;
    }

    pub fn feed_far_end_16k(&mut self, samples: &[f32]) {
        if samples.is_empty() {
            return;
        }
        let mut energy = 0.0_f64;
        for &raw in samples {
            let s = if raw.is_finite() {
                raw.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            self.ref_ring[self.ref_write_pos] = s;
            self.ref_write_pos = (self.ref_write_pos + 1) & REF_RING_MASK;
            self.ref_total_samples = self.ref_total_samples.saturating_add(1);
            energy += (s as f64) * (s as f64);
        }
        let rms = (energy / samples.len() as f64).sqrt() as f32;
        self.fed_since_last_near = self.fed_since_last_near.saturating_add(samples.len());
        self.far_rms_smooth = self.far_rms_smooth * 0.7 + rms * 0.3;
        if rms > 0.0025 || self.far_rms_smooth > 0.0025 {
            self.active_hold_frames = TAIL_HOLD_FRAMES;
        }
    }

    pub fn feed_far_end_stereo_48k(&mut self, stereo_48k: &[f32]) {
        let stereo_frames = stereo_48k.len() / 2;
        let out_n = stereo_frames / 3;
        if out_n == 0 {
            return;
        }
        let mut energy = 0.0_f64;
        for i in 0..out_n {
            let b = i * 6;
            let mut acc = 0.0_f32;
            for k in 0..6 {
                let v = stereo_48k[b + k];
                if v.is_finite() {
                    acc += v;
                }
            }
            let s = (acc * (1.0 / 6.0)).clamp(-1.0, 1.0);
            self.ref_ring[self.ref_write_pos] = s;
            self.ref_write_pos = (self.ref_write_pos + 1) & REF_RING_MASK;
            self.ref_total_samples = self.ref_total_samples.saturating_add(1);
            energy += (s as f64) * (s as f64);
        }
        let rms = (energy / out_n as f64).sqrt() as f32;
        self.fed_since_last_near = self.fed_since_last_near.saturating_add(out_n);
        self.far_rms_smooth = self.far_rms_smooth * 0.7 + rms * 0.3;
        if rms > 0.0025 || self.far_rms_smooth > 0.0025 {
            self.active_hold_frames = TAIL_HOLD_FRAMES;
        }
    }

    #[inline]
    fn ref_at_ago(&self, samples_ago: usize) -> f32 {
        let idx = self.ref_write_pos.wrapping_sub(samples_ago) & REF_RING_MASK;
        self.ref_ring[idx]
    }

    fn estimate_delay(&self, mic: &[f32]) -> (usize, f32) {
        let n_dec = mic.len() / DELAY_DECIM;
        if n_dec < 16 {
            return (self.delay_samples, 0.0);
        }
        let mut mic_dec = [0.0_f32; 256];
        let used_dec = n_dec.min(256);
        let mut mic_sum = 0.0_f64;
        for i in 0..used_dec {
            let b = i * DELAY_DECIM;
            let s = 0.25 * (mic[b] + mic[b + 1] + mic[b + 2] + mic[b + 3]);
            mic_dec[i] = s;
            mic_sum += s as f64;
        }
        let mic_mean = (mic_sum / used_dec as f64) as f32;
        let mut mic_e = 0.0_f64;
        for i in 0..used_dec {
            mic_dec[i] -= mic_mean;
            mic_e += (mic_dec[i] as f64) * (mic_dec[i] as f64);
        }
        if mic_e < 1e-7 {
            return (self.delay_samples, 0.0);
        }
        let max_avail = (self.ref_total_samples as usize)
            .min(REF_RING_LEN.saturating_sub(mic.len() + FILTER_TAPS + 16));
        let max_lag_dec = (max_avail / DELAY_DECIM).min(MAX_DELAY_DECIM);
        if max_lag_dec < 4 {
            return (self.delay_samples, 0.0);
        }

        let mut best_lag_dec = self.delay_samples / DELAY_DECIM;
        let mut best_corr = 0.0_f32;
        let mut ref_dec = [0.0_f32; 256];
        for lag_dec in 0..=max_lag_dec {
            let lag = lag_dec * DELAY_DECIM;
            let mut ref_sum = 0.0_f64;
            for i in 0..used_dec {
                let sample_offset_from_end = mic.len() - i * DELAY_DECIM;
                let base_ago = lag + sample_offset_from_end;
                let r = 0.25
                    * (self.ref_at_ago(base_ago)
                        + self.ref_at_ago(base_ago.saturating_sub(1))
                        + self.ref_at_ago(base_ago.saturating_sub(2))
                        + self.ref_at_ago(base_ago.saturating_sub(3)));
                ref_dec[i] = r;
                ref_sum += r as f64;
            }
            let ref_mean = (ref_sum / used_dec as f64) as f32;
            let mut dot = 0.0_f64;
            let mut ref_e = 0.0_f64;
            for i in 0..used_dec {
                let r = ref_dec[i] - ref_mean;
                dot += (mic_dec[i] as f64) * (r as f64);
                ref_e += (r as f64) * (r as f64);
            }
            if ref_e < 1e-6 {
                continue;
            }
            let corr = (dot.abs() / (mic_e * ref_e + 1e-12).sqrt()) as f32;
            if corr > best_corr {
                best_corr = corr;
                best_lag_dec = lag_dec;
            }
        }
        (best_lag_dec * DELAY_DECIM, best_corr)
    }

    pub fn process_near_end_16k(&mut self, mic: &mut [f32]) -> AecMetrics {
        if mic.is_empty() {
            return AecMetrics::default();
        }
        for s in mic.iter_mut() {
            if !s.is_finite() {
                *s = 0.0;
            }
        }
        if self.active_hold_frames == 0 || self.ref_total_samples < (FILTER_TAPS + mic.len()) as u64 {
            self.fed_since_last_near = 0;
            self.nlp_gain = (self.nlp_gain + 0.25).min(1.0);
            return AecMetrics {
                active: false,
                double_talk: false,
                delay_ms: self.delay_samples as f32 / 16.0,
                erle_db: 0.0,
                residual_gain: self.nlp_gain,
            };
        }
        if self.fed_since_last_near == 0 {
            for _ in 0..mic.len() {
                self.ref_ring[self.ref_write_pos] = 0.0;
                self.ref_write_pos = (self.ref_write_pos + 1) & REF_RING_MASK;
                self.ref_total_samples = self.ref_total_samples.saturating_add(1);
            }
            self.far_rms_smooth *= 0.75;
        }
        self.fed_since_last_near = 0;
        self.active_hold_frames = self.active_hold_frames.saturating_sub(1);
        self.frame_counter = self.frame_counter.wrapping_add(1);

        let n = mic.len();
        let mut mic_e = 0.0_f64;
        for &s in mic.iter() {
            mic_e += (s as f64) * (s as f64);
        }
        let mic_rms = (mic_e / n as f64).sqrt() as f32;

        let mut peak_corr = self.last_peak_corr;
        if !self.delay_locked || (self.frame_counter & 1) == 0 {
            let (est_delay, corr) = self.estimate_delay(mic);
            peak_corr = corr;
            self.last_peak_corr = corr;
            if corr >= 0.22 {
                let target_delay = est_delay.saturating_sub(PRE_CURSOR_SAMPLES);
                let diff = target_delay.abs_diff(self.delay_samples);
                if !self.delay_locked || diff > 80 {
                    self.delay_samples = target_delay;
                    self.delay_locked = true;
                    if diff > 80 {
                        for w in &mut self.weights {
                            *w *= 0.25;
                        }
                    }
                } else if diff > 16 {
                    self.delay_samples = (self.delay_samples * 3 + target_delay) / 4;
                }
            }
        }

        let mut ref_e = 0.0_f64;
        for i in 0..n {
            let ago = self.delay_samples + (n - i);
            let r = self.ref_at_ago(ago);
            ref_e += (r as f64) * (r as f64);
        }
        let ref_rms = (ref_e / n as f64).sqrt() as f32;

        let near_to_far = mic_rms / (ref_rms + 1e-5);
        let pre_double_talk = (peak_corr < 0.28 && near_to_far > 1.25 && mic_rms > 0.025)
            || (mic_rms > 0.24 && peak_corr < 0.28);

        let adapt = !pre_double_talk && ref_rms > 0.003;
        let mu = 0.35_f32;
        let eps = 1e-4_f32;

        let mut echo_e = 0.0_f64;
        let mut out_e = 0.0_f64;
        let mut x_buf = [0.0_f32; FILTER_TAPS];

        for i in 0..n {
            let base_ago = self.delay_samples + (n - i);
            let mut x_norm = eps;
            let mut y_hat = 0.0_f32;
            for k in 0..FILTER_TAPS {
                let xk = self.ref_at_ago(base_ago + k);
                x_buf[k] = xk;
                x_norm += xk * xk;
                y_hat += self.weights[k] * xk;
            }
            let d = mic[i];
            let err = d - y_hat;
            if adapt {
                let step = (mu * err) / x_norm;
                for k in 0..FILTER_TAPS {
                    let nw = (self.weights[k] + step * x_buf[k]).clamp(-4.0, 4.0);
                    self.weights[k] = nw;
                }
            }
            echo_e += (y_hat as f64) * (y_hat as f64);
            let clean = err.clamp(-1.0, 1.0);
            out_e += (clean as f64) * (clean as f64);
            mic[i] = clean;
        }

        let echo_rms = (echo_e / n as f64).sqrt() as f32;
        let out_rms = (out_e / n as f64).sqrt() as f32;
        let erle_db = if mic_rms > 1e-5 && out_rms > 1e-6 {
            (20.0 * (mic_rms / out_rms).log10()).clamp(0.0, 45.0)
        } else {
            0.0
        };

        let echo_ratio = (echo_rms / (mic_rms + 1e-6)).clamp(0.0, 1.0);
        let residual_ratio = (out_rms / (mic_rms + 1e-6)).clamp(0.0, 1.0);
        let post_double_talk =
            out_rms > 0.025 && residual_ratio > 0.65 && echo_ratio < 0.55 && peak_corr < 0.42;
        let double_talk = pre_double_talk || post_double_talk;

        let target_gain = if double_talk {
            1.0_f32
        } else if ref_rms > 0.004 || self.far_rms_smooth > 0.004 {
            if echo_ratio >= 0.45 && residual_ratio < 0.65 {
                (residual_ratio * residual_ratio).clamp(0.025, 0.25)
            } else if peak_corr >= 0.42 && residual_ratio < 0.88 {
                (1.0 - peak_corr).clamp(0.025, 0.25)
            } else if near_to_far < 0.9 && peak_corr >= 0.30 {
                0.12
            } else {
                1.0
            }
        } else {
            1.0_f32
        };

        let alpha = if target_gain < self.nlp_gain { 0.65 } else { 0.25 };
        self.nlp_gain += alpha * (target_gain - self.nlp_gain);
        if self.nlp_gain < 0.995 {
            for s in mic.iter_mut() {
                *s = (*s * self.nlp_gain).clamp(-1.0, 1.0);
            }
        }

        AecMetrics {
            active: true,
            double_talk,
            delay_ms: self.delay_samples as f32 / 16.0,
            erle_db,
            residual_gain: self.nlp_gain,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_signal(n: usize, seed: u64, tone_hz: f32) -> Vec<f32> {
        let mut x = seed;
        let mut out = Vec::with_capacity(n);
        let mut lp = 0.0_f32;
        for i in 0..n {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let w = (((x >> 32) as i32) as f32 / (i32::MAX as f32)) * 0.45;
            let tone = (2.0 * std::f32::consts::PI * tone_hz * (i as f32) / 16000.0).sin() * 0.15;
            lp = lp * 0.65 + (w + tone) * 0.35;
            out.push(lp.clamp(-0.9, 0.9));
        }
        out
    }

    #[test]
    fn nlms_cancels_delayed_room_echo_by_over_15_db() {
        let mut aec = SpeakerEchoCanceller::new();
        let total = 16_000 * 2;
        let far = synth_signal(total, 0x1234_5678, 220.0);
        let delay = 1040usize;
        let frame = 512usize;

        let mut mic_in_e = 0.0_f64;
        let mut mic_out_e = 0.0_f64;

        let mut pos = 0usize;
        while pos + frame <= total {
            aec.feed_far_end_16k(&far[pos..pos + frame]);
            let mut mic = vec![0.0_f32; frame];
            for i in 0..frame {
                let g = pos + i;
                let mut e = 0.0_f32;
                if g >= delay {
                    e += 0.62 * far[g - delay];
                }
                if g >= delay + 19 {
                    e -= 0.24 * far[g - delay - 19];
                }
                if g >= delay + 53 {
                    e += 0.11 * far[g - delay - 53];
                }
                mic[i] = e;
            }
            let raw_e: f64 = mic.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let _m = aec.process_near_end_16k(&mut mic);
            let res_e: f64 = mic.iter().map(|&v| (v as f64) * (v as f64)).sum();
            if pos >= 12_000 {
                mic_in_e += raw_e;
                mic_out_e += res_e;
            }
            pos += frame;
        }
        let erle_db = 10.0 * ((mic_in_e + 1e-12) / (mic_out_e + 1e-12)).log10();
        assert!(erle_db >= 15.0, "expected ERLE >= 15 dB, got {:.2} dB", erle_db);
    }

    #[test]
    fn double_talk_preserves_loud_near_end_speech() {
        let mut aec = SpeakerEchoCanceller::new();
        let total = 16_000;
        let far = synth_signal(total, 0x9999, 190.0);
        let near = synth_signal(total, 0xBEEF, 310.0);
        let delay = 640usize;
        let frame = 512usize;

        let mut pos = 0usize;
        let mut last_out_rms = 0.0_f32;
        while pos + frame <= total {
            aec.feed_far_end_16k(&far[pos..pos + frame]);
            let mut mic = vec![0.0_f32; frame];
            for i in 0..frame {
                let g = pos + i;
                let echo = if g >= delay { 0.25 * far[g - delay] } else { 0.0 };
                let speech = if pos >= 10_000 { near[g] * 1.4 } else { 0.0 };
                mic[i] = (echo + speech).clamp(-1.0, 1.0);
            }
            let _ = aec.process_near_end_16k(&mut mic);
            if pos >= 12_000 {
                last_out_rms = (mic.iter().map(|&v| v * v).sum::<f32>() / frame as f32).sqrt();
            }
            pos += frame;
        }
        assert!(last_out_rms > 0.08, "near-end speech was over-suppressed: rms={}", last_out_rms);
    }
}
