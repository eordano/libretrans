use crate::types::{MonoF32At16k, MonoF32At24k, MonoF32At48k};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BluetoothAudioProfile {
    AsymmetricPhoneMicA2dpOut,
    LeAudioIsochronousLc3,
    ClassicHfpScoFallback,
    DualPhoneBleRelay,
}

impl BluetoothAudioProfile {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AsymmetricPhoneMicA2dpOut => "asymmetric_phone_mic_a2dp_out",
            Self::LeAudioIsochronousLc3 => "le_audio_isochronous_lc3",
            Self::ClassicHfpScoFallback => "classic_hfp_sco_fallback",
            Self::DualPhoneBleRelay => "dual_phone_ble_relay",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "asymmetric" | "a2dp" | "asymmetric_phone_mic_a2dp_out" => {
                Some(Self::AsymmetricPhoneMicA2dpOut)
            }
            "le_audio" | "lc3" | "le_audio_isochronous_lc3" => Some(Self::LeAudioIsochronousLc3),
            "sco" | "hfp" | "classic_hfp_sco_fallback" => Some(Self::ClassicHfpScoFallback),
            "ble_relay" | "dual_phone" | "dual_phone_ble_relay" => Some(Self::DualPhoneBleRelay),
            _ => None,
        }
    }

    pub fn preserves_wideband_playback(self) -> bool {
        !matches!(self, Self::ClassicHfpScoFallback)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BluetoothRoutingPolicy {
    pub preferred: BluetoothAudioProfile,
    pub allow_sco_fallback: bool,
    pub enable_aec: bool,
    pub duck_ambient_on_tts: bool,
}

impl Default for BluetoothRoutingPolicy {
    fn default() -> Self {
        Self {
            preferred: BluetoothAudioProfile::AsymmetricPhoneMicA2dpOut,
            allow_sco_fallback: false,
            enable_aec: true,
            duck_ambient_on_tts: true,
        }
    }
}

impl BluetoothRoutingPolicy {
    pub fn negotiate(&self, peer_supports_le_audio: bool, has_nearby_peer: bool) -> BluetoothAudioProfile {
        match self.preferred {
            BluetoothAudioProfile::LeAudioIsochronousLc3 if peer_supports_le_audio => {
                BluetoothAudioProfile::LeAudioIsochronousLc3
            }
            BluetoothAudioProfile::LeAudioIsochronousLc3 => {
                BluetoothAudioProfile::AsymmetricPhoneMicA2dpOut
            }
            BluetoothAudioProfile::DualPhoneBleRelay if has_nearby_peer => {
                BluetoothAudioProfile::DualPhoneBleRelay
            }
            BluetoothAudioProfile::DualPhoneBleRelay => {
                BluetoothAudioProfile::AsymmetricPhoneMicA2dpOut
            }
            BluetoothAudioProfile::ClassicHfpScoFallback if !self.allow_sco_fallback => {
                BluetoothAudioProfile::AsymmetricPhoneMicA2dpOut
            }
            other => other,
        }
    }
}

pub fn peak_amplitude(samples: &[f32]) -> f32 {
    samples.iter().fold(0.0_f32, |acc, &s| {
        if s.is_finite() {
            acc.max(s.abs())
        } else {
            acc
        }
    })
}

pub fn rms_energy(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples
        .iter()
        .map(|&s| {
            if s.is_finite() {
                let v = s as f64;
                v * v
            } else {
                0.0
            }
        })
        .sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
}

pub fn downsample_48k_to_16k(input: &MonoF32At48k) -> MonoF32At16k {
    let mut out = Vec::with_capacity(input.len() / 3);
    for chunk in input.samples().chunks_exact(3) {
        out.push((chunk[0] + chunk[1] + chunk[2]) / 3.0);
    }
    MonoF32At16k::new(out)
}

pub fn upsample_24k_to_48k(input: &MonoF32At24k) -> MonoF32At48k {
    let s = input.samples();
    let mut out = Vec::with_capacity(s.len() * 2);
    for i in 0..s.len() {
        let cur = s[i];
        let next = s.get(i + 1).copied().unwrap_or(cur);
        out.push(cur);
        out.push(0.5 * (cur + next));
    }
    MonoF32At48k::new(out)
}

pub fn synth_tone_24k(freq_hz: f32, duration_ms: u32, amplitude: f32) -> MonoF32At24k {
    let n = (MonoF32At24k::SAMPLE_RATE as u64 * duration_ms as u64 / 1000) as usize;
    let sr = MonoF32At24k::SAMPLE_RATE as f32;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f32 / sr;
        let v = (2.0 * std::f32::consts::PI * freq_hz * t).sin() * amplitude;
        out.push(v.clamp(-1.0, 1.0));
    }
    MonoF32At24k::new(out)
}

pub fn synth_speech_like_16k(duration_ms: u32, amplitude: f32) -> MonoF32At16k {
    let n = (MonoF32At16k::SAMPLE_RATE as u64 * duration_ms as u64 / 1000) as usize;
    let sr = MonoF32At16k::SAMPLE_RATE as f32;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f32 / sr;
        let env = 0.5 + 0.5 * (2.0 * std::f32::consts::PI * 4.0 * t).sin();
        let carrier = 0.6 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
            + 0.4 * (2.0 * std::f32::consts::PI * 660.0 * t).sin();
        out.push((carrier * env * amplitude).clamp(-1.0, 1.0));
    }
    MonoF32At16k::new(out)
}
