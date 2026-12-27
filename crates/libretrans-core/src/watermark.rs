const WATERMARK_MAGIC: u16 = 0xA;
const BITS_PER_PAYLOAD: usize = 16;
const CHIPS_PER_BIT: usize = 256;
const CARRIER_HZ_L: f32 = 3150.0;
const CARRIER_HZ_R: f32 = 3950.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProvenancePayload {
    pub cloned: bool,
    pub offline: bool,
    pub speaker_id: u8,
}

impl ProvenancePayload {
    pub fn pack(self) -> u16 {
        let body = ((WATERMARK_MAGIC & 0x0F) << 12)
            | ((self.cloned as u16) << 11)
            | ((self.offline as u16) << 10)
            | (((self.speaker_id as u16) & 0x0F) << 6);
        let crc = crc6(body >> 6);
        body | (crc & 0x3F)
    }

    pub fn unpack(bits: u16) -> Option<Self> {
        if ((bits >> 12) & 0x0F) != WATERMARK_MAGIC {
            return None;
        }
        let expected_crc = crc6(bits >> 6);
        if (bits & 0x3F) != expected_crc {
            return None;
        }
        Some(Self {
            cloned: ((bits >> 11) & 1) != 0,
            offline: ((bits >> 10) & 1) != 0,
            speaker_id: ((bits >> 6) & 0x0F) as u8,
        })
    }

    pub fn to_bit_array(self) -> [i32; BITS_PER_PAYLOAD] {
        let packed = self.pack();
        let mut out = [0_i32; BITS_PER_PAYLOAD];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = ((packed >> (15 - i)) & 1) as i32;
        }
        out
    }
}

fn crc6(data10: u16) -> u16 {
    let mut rem = data10 & 0x03FF;
    for _ in 0..10 {
        if (rem & 0x0200) != 0 {
            rem = (rem << 1) ^ 0x0367;
        } else {
            rem <<= 1;
        }
        rem &= 0x03FF;
    }
    (rem >> 4) & 0x3F
}

fn pn_chip(seed: u32, idx: usize) -> f32 {
    let mut x = seed.wrapping_add((idx as u32).wrapping_mul(0x9E37_79B9));
    x ^= x >> 16;
    x = x.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 13;
    if (x & 1) == 0 { 1.0 } else { -1.0 }
}

pub struct PostMixWatermarker {
    sample_rate: u32,
    sample_cursor: u64,
    enabled: bool,
    payload: ProvenancePayload,
    strength: f32,
    omega_l: f64,
    omega_r: f64,
    step_l_re: f64,
    step_l_im: f64,
    step_r_re: f64,
    step_r_im: f64,
}

impl Default for PostMixWatermarker {
    fn default() -> Self {
        Self::new(48_000)
    }
}

impl PostMixWatermarker {
    pub fn new(sample_rate: u32) -> Self {
        let sr = sample_rate.max(16_000);
        let omega_l = 2.0 * std::f64::consts::PI * (CARRIER_HZ_L as f64) / (sr as f64);
        let omega_r = 2.0 * std::f64::consts::PI * (CARRIER_HZ_R as f64) / (sr as f64);
        let (step_l_im, step_l_re) = omega_l.sin_cos();
        let (step_r_im, step_r_re) = omega_r.sin_cos();
        Self {
            sample_rate: sr,
            sample_cursor: 0,
            enabled: true,
            payload: ProvenancePayload {
                cloned: false,
                offline: false,
                speaker_id: 0,
            },
            strength: 0.0085,
            omega_l,
            omega_r,
            step_l_re,
            step_l_im,
            step_r_re,
            step_r_im,
        }
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    pub fn set_payload(&mut self, payload: ProvenancePayload) {
        self.payload = payload;
    }

    pub fn current_payload_u16(&self) -> u16 {
        self.payload.pack()
    }

    pub fn reset(&mut self) {
        self.sample_cursor = 0;
    }

    pub fn embed_stereo_block(&mut self, interleaved_stereo: &mut [f32]) {
        if !self.enabled || interleaved_stereo.len() < 2 {
            return;
        }
        let frames = interleaved_stereo.len() / 2;
        let bits = self.payload.pack();
        let frame_len = (BITS_PER_PAYLOAD * CHIPS_PER_BIT) as u64;
        let _ = self.sample_rate;
        let (mut sin_l, mut cos_l) = (self.omega_l * (self.sample_cursor as f64)).sin_cos();
        let (mut sin_r, mut cos_r) = (self.omega_r * (self.sample_cursor as f64)).sin_cos();

        for f in 0..frames {
            let l = interleaved_stereo[f * 2];
            let r = interleaved_stereo[f * 2 + 1];
            let env = (l.abs().max(r.abs()) * 0.65).clamp(0.0, 0.45);
            if env > 0.004 {
                let pos = (self.sample_cursor % frame_len) as usize;
                let bit_idx = pos / CHIPS_PER_BIT;
                let chip_idx = pos % CHIPS_PER_BIT;
                let bit_val = if ((bits >> (15 - bit_idx)) & 1) != 0 { 1.0_f32 } else { -1.0_f32 };
                let amp = (self.strength + env * 0.025).min(0.018);
                let mark_l = bit_val * pn_chip(0x1357_9BDF, chip_idx) * (cos_l as f32) * amp;
                let mark_r = bit_val * pn_chip(0x2468_ACE1, chip_idx) * (cos_r as f32) * amp;
                interleaved_stereo[f * 2] = (l + mark_l).clamp(-1.0, 1.0);
                interleaved_stereo[f * 2 + 1] = (r + mark_r).clamp(-1.0, 1.0);
            }
            let next_cos_l = cos_l * self.step_l_re - sin_l * self.step_l_im;
            sin_l = sin_l * self.step_l_re + cos_l * self.step_l_im;
            cos_l = next_cos_l;
            let next_cos_r = cos_r * self.step_r_re - sin_r * self.step_r_im;
            sin_r = sin_r * self.step_r_re + cos_r * self.step_r_im;
            cos_r = next_cos_r;
            self.sample_cursor = self.sample_cursor.wrapping_add(1);
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct WatermarkDetection {
    pub detected: bool,
    pub payload_u16: u16,
    pub crc_ok: bool,
    pub confidence: f32,
}

pub fn detect_postmix_channel(samples: &[f32], sample_rate: u32, right_channel: bool) -> WatermarkDetection {
    let frame_len = BITS_PER_PAYLOAD * CHIPS_PER_BIT;
    if samples.len() < frame_len || sample_rate < 16_000 {
        return WatermarkDetection {
            detected: false,
            payload_u16: 0,
            crc_ok: false,
            confidence: 0.0,
        };
    }
    let seed = if right_channel { 0x2468_ACE1 } else { 0x1357_9BDF };
    let carrier = if right_channel { CARRIER_HZ_R } else { CARRIER_HZ_L };
    let omega = 2.0 * std::f64::consts::PI * (carrier as f64) / (sample_rate as f64);
    let (step_im, step_re) = omega.sin_cos();
    let mut cos_p = 1.0_f64;
    let mut sin_p = 0.0_f64;
    let mut bit_scores = [0.0_f32; BITS_PER_PAYLOAD];
    let mut bit_energy = [0.0_f32; BITS_PER_PAYLOAD];

    for (idx, &s) in samples.iter().enumerate() {
        let pos = idx % frame_len;
        let bit_idx = pos / CHIPS_PER_BIT;
        let chip_idx = pos % CHIPS_PER_BIT;
        let basis = pn_chip(seed, chip_idx) * (cos_p as f32);
        bit_scores[bit_idx] += s * basis;
        bit_energy[bit_idx] += s * s + 1e-9;
        let next_cos = cos_p * step_re - sin_p * step_im;
        sin_p = sin_p * step_re + cos_p * step_im;
        cos_p = next_cos;
    }

    let mut bits: u16 = 0;
    let mut norm_acc = 0.0_f32;
    for i in 0..BITS_PER_PAYLOAD {
        if bit_scores[i] >= 0.0 {
            bits |= 1 << (15 - i);
        }
        norm_acc += bit_scores[i].abs() / (bit_energy[i].sqrt() + 1e-6);
    }
    let confidence = (norm_acc / BITS_PER_PAYLOAD as f32).clamp(0.0, 1.0);
    let crc_ok = ProvenancePayload::unpack(bits).is_some();
    WatermarkDetection {
        detected: crc_ok && confidence > 0.04,
        payload_u16: bits,
        crc_ok,
        confidence,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    #[test]
    fn postmix_watermark_roundtrips_independently_on_both_stereo_channels() {
        let mut wm = PostMixWatermarker::new(48_000);
        let payload = ProvenancePayload {
            cloned: true,
            offline: false,
            speaker_id: 2,
        };
        wm.set_payload(payload);

        let frames = 48_000usize;
        let mut stereo = vec![0.0_f32; frames * 2];
        for f in 0..frames {
            let t = f as f32 / 48_000.0;
            stereo[f * 2] = 0.25 * (2.0 * PI * 440.0 * t).sin();
            stereo[f * 2 + 1] = 0.20 * (2.0 * PI * 660.0 * t).sin();
        }
        wm.embed_stereo_block(&mut stereo);

        let left: Vec<f32> = stereo.iter().step_by(2).copied().collect();
        let right: Vec<f32> = stereo.iter().skip(1).step_by(2).copied().collect();

        let det_l = detect_postmix_channel(&left, 48_000, false);
        let det_r = detect_postmix_channel(&right, 48_000, true);
        assert!(det_l.detected && det_l.crc_ok);
        assert!(det_r.detected && det_r.crc_ok);
        assert_eq!(det_l.payload_u16, payload.pack());
        assert_eq!(det_r.payload_u16, payload.pack());
        assert_eq!(ProvenancePayload::unpack(det_l.payload_u16), Some(payload));
    }
}
