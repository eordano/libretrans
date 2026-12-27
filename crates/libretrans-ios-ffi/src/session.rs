use std::collections::HashMap;

use libretrans_core::audio::{
    peak_amplitude, rms_energy, BluetoothAudioProfile, BluetoothRoutingPolicy,
};
use libretrans_core::eou::{combine_fusion, sigmoid_lerp, EouConfig, FusionRule};
use libretrans_core::spatial::{
    estimate_f0_hz, PriorityPolicy, SpeakerRegistry, SpatialMixer, MIXER_BLOCK_FRAMES,
};
use libretrans_core::state::{MultiTrackSessionState, SessionState};
use libretrans_core::types::{ItemId, Millis};

const AGC_TARGET_RMS: f32 = 0.14;
const AGC_PEAK_CEILING: f32 = 0.92;
const AGC_MIN_SPEECH_RMS: f32 = 0.0004;
const AGC_MAX_GAIN: f32 = 36.0;
const AGC_MIN_GAIN: f32 = 0.5;
const CASING_UPPERCASE_THRESHOLD: f32 = 0.85;
const ALIGN_BASE_WORD_WEIGHT: f64 = 1.6;
const ALIGN_CHAR_WEIGHT: f64 = 0.55;
const ALIGN_SOFT_PUNCT_WEIGHT: f64 = 1.4;
const ALIGN_STRONG_PUNCT_WEIGHT: f64 = 2.6;
const ALIGN_DEFAULT_SAMPLE_RATE: u32 = 24_000;

#[derive(Clone, Debug)]
pub struct WordAudioSpan {
    pub word: String,
    pub sentence_index: usize,
    pub word_index: usize,
    pub start_ms: u64,
    pub end_ms: u64,
    pub start_sample: usize,
    pub end_sample: usize,
}

pub struct LtSession {
    pub state: SessionState,
    pub multi_track: MultiTrackSessionState,
    pub speakers: SpeakerRegistry,
    pub spatial_mixer: SpatialMixer,
    pub render_scratch: Vec<f32>,
    pub eou: EouConfig,
    pub bt_policy: BluetoothRoutingPolicy,
    pub global_epoch: u64,
    pub track_epochs: HashMap<u32, u64>,
    pub track_word_spans_json: HashMap<u32, String>,
    pub track_uncertainties: HashMap<u32, f32>,
    pub barge_in_seq: u64,
}

impl Default for LtSession {
    fn default() -> Self {
        Self::new()
    }
}

impl LtSession {
    pub fn new() -> Self {
        let mut state = SessionState::new();
        let _ = state.activate(Millis::zero());
        let mut eou = EouConfig::default();
        eou.fusion_rule = FusionRule::Gated;
        Self {
            state,
            multi_track: MultiTrackSessionState::new(6),
            speakers: SpeakerRegistry::default(),
            spatial_mixer: SpatialMixer::new(),
            render_scratch: vec![0.0_f32; MIXER_BLOCK_FRAMES * 2],
            eou,
            bt_policy: BluetoothRoutingPolicy::default(),
            global_epoch: 0,
            track_epochs: HashMap::new(),
            track_word_spans_json: HashMap::new(),
            track_uncertainties: HashMap::new(),
            barge_in_seq: 0,
        }
    }

    pub fn assign_speaker_json(
        &mut self,
        embedding: &[f32],
        pcm16k_for_f0: &[f32],
        az_deg: f32,
        unc_deg: f32,
    ) -> String {
        let f0 = estimate_f0_hz(pcm16k_for_f0);
        let (hint, doa_conf) = if !az_deg.is_finite() || !unc_deg.is_finite() || unc_deg <= 0.0 {
            (None, 0.0_f32)
        } else if unc_deg <= 1.0 {
            (Some(az_deg), unc_deg)
        } else if unc_deg < 45.0 {
            let conf = ((42.0 - unc_deg) / 26.0).clamp(0.05, 1.0);
            (Some(az_deg), conf)
        } else {
            (None, 0.0_f32)
        };
        let res = self.speakers.assign_or_create(embedding, f0, hint, doa_conf);
        let alt_json = match res.alt_azimuth_deg {
            Some(a) => format!("{:.2}", a),
            None => "null".to_string(),
        };
        let match_id = match res.possible_match_speaker_id {
            Some(id) => id as i32,
            None => -1,
        };
        format!(
            "{{\"speaker_id\":{},\"is_new\":{},\"azimuth_deg\":{:.2},\"uncertainty_deg\":{:.1},\"has_direction\":{},\"alt_azimuth_deg\":{},\"seat_label\":\"{}\",\"cosine_similarity\":{:.4},\"f0_hz\":{:.1},\"voice_slot\":{},\"possible_match_speaker_id\":{},\"possible_match_similarity\":{:.4}}}",
            res.speaker_id,
            res.is_new,
            res.azimuth_deg,
            res.uncertainty_deg,
            res.has_direction,
            alt_json,
            res.seat_label,
            res.cosine_similarity,
            res.median_f0_hz,
            res.voice_slot,
            match_id,
            res.possible_match_similarity
        )
    }

    pub fn merge_speakers(&mut self, from_id: u32, into_id: u32) -> bool {
        let merged = self.speakers.merge_speakers(from_id, into_id);
        if merged {
            self.spatial_mixer.barge_in_track(from_id);
            self.multi_track.remove_track(from_id);
            self.track_epochs.remove(&from_id);
            self.track_word_spans_json.remove(&from_id);
            self.track_uncertainties.remove(&from_id);
            if self.spatial_mixer.focused_track() == Some(from_id) {
                self.spatial_mixer.set_focus_track(Some(into_id));
            }
        }
        merged
    }

    pub fn forget_speaker(&mut self, speaker_id: u32) -> bool {
        let removed = self.speakers.forget_speaker(speaker_id);
        if removed {
            self.spatial_mixer.forget_track(speaker_id);
            self.multi_track.remove_track(speaker_id);
            self.track_epochs.remove(&speaker_id);
            self.track_word_spans_json.remove(&speaker_id);
            self.track_uncertainties.remove(&speaker_id);
            if self.spatial_mixer.focused_track() == Some(speaker_id) {
                self.spatial_mixer.set_focus_track(None);
            }
        }
        removed
    }

    pub fn reset_speakers(&mut self) {
        self.speakers.clear();
        self.multi_track.clear();
        self.spatial_mixer.reset();
        self.track_epochs.clear();
        self.track_word_spans_json.clear();
        self.track_uncertainties.clear();
    }

    pub fn set_focus_track(&mut self, track_id: i32) -> bool {
        if track_id < 0 {
            self.spatial_mixer.set_focus_track(None);
            true
        } else if self.speakers.contains_speaker(track_id as u32) {
            self.spatial_mixer.set_focus_track(Some(track_id as u32));
            true
        } else {
            false
        }
    }

    pub fn set_spatial_config(&mut self, policy: &str, spatial_bypass: bool) {
        self.spatial_mixer.set_policy(PriorityPolicy::parse(policy));
        self.spatial_mixer.set_spatial_bypass(spatial_bypass);
    }

    pub fn configure_chunker(&mut self, clause_min_words: usize, sentence_only: bool) {
        let effective = if sentence_only {
            usize::MAX / 4
        } else {
            clause_min_words.max(1)
        };
        self.multi_track.set_clause_min_words(effective);
    }

    pub fn push_track_pcm24k(
        &mut self,
        track_id: u32,
        epoch: u64,
        pcm24k: &[f32],
        az_deg: f32,
        unc_deg: f32,
        word_spans_json: Option<&str>,
    ) -> bool {
        if pcm24k.is_empty() {
            return false;
        }
        if let Some(&prev_ep) = self.track_epochs.get(&track_id) {
            if epoch < prev_ep {
                return false;
            }
        }
        self.track_epochs.insert(track_id, epoch);
        if epoch > self.global_epoch {
            self.global_epoch = epoch;
        }
        if unc_deg.is_finite() && unc_deg > 0.0 {
            self.track_uncertainties.insert(track_id, unc_deg);
        }
        if let Some(ws) = word_spans_json {
            if !ws.trim().is_empty() {
                self.track_word_spans_json.insert(track_id, ws.to_string());
            }
        }
        self.spatial_mixer
            .push_pcm24k_mono(track_id, epoch, pcm24k, az_deg);
        true
    }

    pub fn render_spatial_block_48k(&mut self, out_stereo: &mut [f32]) -> String {
        if !self.spatial_mixer.has_active_audio() {
            out_stereo.fill(0.0);
            return "{\"has_active\":false,\"tracks\":[]}".to_string();
        }
        let even_len = out_stereo.len() & !1usize;
        if even_len == 0 {
            return "{\"has_active\":false,\"tracks\":[]}".to_string();
        }
        if self.render_scratch.len() != even_len {
            self.render_scratch.resize(even_len, 0.0);
        }
        let snaps = self
            .spatial_mixer
            .render_block_48k_f32(&mut self.render_scratch);
        out_stereo[..even_len].copy_from_slice(&self.render_scratch);
        if out_stereo.len() > even_len {
            out_stereo[even_len..].fill(0.0);
        }
        let has_active = self.spatial_mixer.has_active_audio()
            || self.render_scratch.iter().any(|&v| v.abs() > 1e-5);
        let mut tracks_json = String::from("[");
        for (i, s) in snaps.iter().enumerate() {
            if i > 0 {
                tracks_json.push(',');
            }
            tracks_json.push_str(&format!(
                "{{\"track_id\":{},\"played_ms\":{},\"remaining_ms\":{},\"azimuth_deg\":{:.1},\"active\":{},\"waiting_for_turn\":{}}}",
                s.track_id, s.played_ms, s.remaining_ms, s.azimuth_deg, s.active, s.waiting_for_turn
            ));
        }
        tracks_json.push(']');
        format!(
            "{{\"has_active\":{},\"tracks\":{}}}",
            has_active, tracks_json
        )
    }

    pub fn barge_in(&mut self, track_id: i32) -> u64 {
        self.barge_in_seq = self.barge_in_seq.saturating_add(1);
        let item_id = ItemId::new(format!("barge_{}", self.barge_in_seq));
        if track_id < 0 {
            self.spatial_mixer.stop_all_immediate();
            let _ = self.state.on_vad_speech_started(item_id, Millis::zero());
            self.global_epoch = self
                .global_epoch
                .max(self.state.last_epoch.raw())
                .saturating_add(1);
            let new_ep = self.global_epoch;
            for ep in self.track_epochs.values_mut() {
                *ep = new_ep;
            }
            self.multi_track.clear();
            new_ep
        } else {
            let tid = track_id as u32;
            let _played_ms = self.spatial_mixer.barge_in_track(tid);
            let track_sess = self.multi_track.track_mut(tid);
            let _ = track_sess.state.on_vad_speech_started(item_id, Millis::zero());
            let _ = track_sess.chunker.take_flush();
            let prev_track_ep = self.track_epochs.get(&tid).copied().unwrap_or(0);
            let new_ep = self
                .global_epoch
                .max(prev_track_ep)
                .max(track_sess.state.last_epoch.raw())
                .saturating_add(1);
            self.global_epoch = new_ep;
            self.track_epochs.insert(tid, new_ep);
            new_ep
        }
    }

    pub fn push_clause_delta(&mut self, track_id: u32, delta: &str) -> String {
        self.multi_track
            .track_mut(track_id)
            .chunker
            .feed(delta)
            .join("\n")
    }

    pub fn flush_clause(&mut self, track_id: u32) -> String {
        self.multi_track
            .track_mut(track_id)
            .chunker
            .take_flush()
            .unwrap_or_default()
    }

    pub fn negotiate_bluetooth_json(
        &mut self,
        preferred_policy: Option<&str>,
        allow_sco_fallback: bool,
        peer_le_audio: bool,
        has_nearby_peer: bool,
    ) -> String {
        if let Some(p) = preferred_policy.and_then(BluetoothAudioProfile::parse) {
            self.bt_policy.preferred = p;
        }
        self.bt_policy.allow_sco_fallback = allow_sco_fallback;
        let profile = self.bt_policy.negotiate(peer_le_audio, has_nearby_peer);
        let wideband = profile.preserves_wideband_playback();
        format!(
            "{{\"profile\":\"{}\",\"wideband\":{},\"sco_warning\":{},\"aec\":{}}}",
            profile.as_str(),
            wideband,
            !wideband,
            self.bt_policy.enable_aec
        )
    }

    pub fn score_eou_json(
        &self,
        p_text: f32,
        p_audio: f32,
        transcript: &str,
        audio_ms: u32,
    ) -> String {
        let prob = combine_fusion(
            self.eou.fusion_rule,
            p_text,
            p_audio,
            self.eou.fusion_weight_text,
            transcript,
            audio_ms,
        );
        let raw_delay = sigmoid_lerp(
            prob,
            self.eou.p_threshold,
            1.0,
            self.eou.max_delay_ms as u64,
            self.eou.min_delay_ms as u64,
        );
        let delay = raw_delay.min(self.eou.silence_hard_cap_ms as u64);
        let suppress = (audio_ms as u64) < self.eou.min_speech_for_response_ms
            || transcript.trim().is_empty();
        format!(
            "{{\"prob\":{:.4},\"delay_ms\":{},\"suppress_backchannel\":{}}}",
            prob, delay, suppress
        )
    }
}

pub fn apply_speech_only_agc(samples: &[f32], apply_gain: bool) -> Vec<f32> {
    if samples.is_empty() {
        return Vec::new();
    }
    if !apply_gain {
        return samples
            .iter()
            .map(|&s| if s.is_finite() { s } else { 0.0 })
            .collect();
    }
    let rms = rms_energy(samples);
    let peak = peak_amplitude(samples);
    if !rms.is_finite()
        || !peak.is_finite()
        || rms < AGC_MIN_SPEECH_RMS
        || peak < AGC_MIN_SPEECH_RMS
    {
        return samples
            .iter()
            .map(|&s| if s.is_finite() { s } else { 0.0 })
            .collect();
    }
    let desired = AGC_TARGET_RMS / rms;
    let peak_limited = AGC_PEAK_CEILING / peak;
    let gain = desired.min(peak_limited).clamp(AGC_MIN_GAIN, AGC_MAX_GAIN);
    samples
        .iter()
        .map(|&s| {
            if s.is_finite() {
                (s * gain).clamp(-1.0, 1.0)
            } else {
                0.0
            }
        })
        .collect()
}

pub fn normalize_asr_casing(text: &str) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let mut alpha_count = 0usize;
    let mut upper_count = 0usize;
    for c in trimmed.chars() {
        if c.is_alphabetic() {
            alpha_count += 1;
            if c.is_uppercase() {
                upper_count += 1;
            }
        }
    }
    if alpha_count == 0
        || (upper_count as f32 / alpha_count as f32) <= CASING_UPPERCASE_THRESHOLD
    {
        return trimmed.to_string();
    }
    let lower = trimmed.to_lowercase();
    let mut out = String::with_capacity(lower.len());
    let mut cap_next = true;
    for ch in lower.chars() {
        if cap_next && ch.is_alphabetic() {
            for uc in ch.to_uppercase() {
                out.push(uc);
            }
            cap_next = false;
        } else {
            out.push(ch);
            if matches!(ch, '.' | '!' | '?' | '\n') {
                cap_next = true;
            }
        }
    }
    out
}

pub fn align_words_to_audio_ms(
    translated_text: &str,
    total_audio_ms: u64,
    sample_rate: u32,
) -> Vec<WordAudioSpan> {
    let sr = if sample_rate == 0 {
        ALIGN_DEFAULT_SAMPLE_RATE
    } else {
        sample_rate
    };
    let words: Vec<&str> = translated_text.split_whitespace().collect();
    if words.is_empty() || total_audio_ms == 0 {
        return Vec::new();
    }
    let mut weights: Vec<f64> = Vec::with_capacity(words.len());
    let mut total_w = 0.0_f64;
    for w in &words {
        let chars = w.chars().filter(|c| c.is_alphanumeric()).count() as f64;
        let punct_pause = match w.chars().last() {
            Some('.' | '!' | '?' | '。' | '！' | '？') => ALIGN_STRONG_PUNCT_WEIGHT,
            Some(',' | ';' | ':' | '，' | '；') => ALIGN_SOFT_PUNCT_WEIGHT,
            _ => 0.0,
        };
        let wt = ALIGN_BASE_WORD_WEIGHT + chars * ALIGN_CHAR_WEIGHT + punct_pause;
        weights.push(wt);
        total_w += wt;
    }

    let mut spans = Vec::with_capacity(words.len());
    let mut cursor_w = 0.0_f64;
    let mut sentence_index = 0usize;
    for (idx, (&word, &wt)) in words.iter().zip(weights.iter()).enumerate() {
        let start_ms = ((cursor_w / total_w) * total_audio_ms as f64).round() as u64;
        cursor_w += wt;
        let end_ms = if idx + 1 == words.len() {
            total_audio_ms
        } else {
            (((cursor_w / total_w) * total_audio_ms as f64).round() as u64).max(start_ms + 1)
        }
        .min(total_audio_ms);
        let start_sample = (start_ms as usize).saturating_mul(sr as usize) / 1000;
        let end_sample = (end_ms as usize).saturating_mul(sr as usize) / 1000;
        spans.push(WordAudioSpan {
            word: word.to_string(),
            sentence_index,
            word_index: idx,
            start_ms,
            end_ms,
            start_sample,
            end_sample,
        });
        if matches!(word.chars().last(), Some('.' | '!' | '?' | '。' | '！' | '？')) {
            sentence_index += 1;
        }
    }
    spans
}

pub fn word_spans_to_json(spans: &[WordAudioSpan]) -> String {
    let mut out = String::from("[");
    for (idx, s) in spans.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"word\":\"{}\",\"sentence_index\":{},\"word_index\":{},\"start_ms\":{},\"end_ms\":{},\"start_sample\":{},\"end_sample\":{}}}",
            escape_json(&s.word),
            s.sentence_index,
            s.word_index,
            s.start_ms,
            s.end_ms,
            s.start_sample,
            s.end_sample
        ));
    }
    out.push(']');
    out
}

pub fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out
}
