use std::sync::atomic::Ordering;
use std::sync::Arc;

use libretrans_alt_sme2_executorch::isa::ArmIsaLevel;
use libretrans_alt_sme2_executorch::vits_aligned::WordAudioSpan;
use libretrans_alt_sme2_executorch::{Sme2ExecuTorchConfig, Sme2ExecuTorchStack};
use libretrans_core::aec::{AecMetrics, SpeakerEchoCanceller};
use libretrans_core::audio::{peak_amplitude, rms_energy, BluetoothAudioProfile, BluetoothRoutingPolicy};
use libretrans_core::chunker::{ClauseChunker, PrefixStabilizer};
use libretrans_core::eou::{combine_fusion, sigmoid_lerp, Eagerness, EouConfig, FusionRule};
use libretrans_core::pipeline::{ThermalStatus, TranslationRequest, TranslationStack};
use libretrans_core::spatial::{
    band_limited_gcc_phat_doa_48k, estimate_f0_hz, PriorityPolicy, SpeakerRegistry, SpatialMixer,
    MIXER_BLOCK_FRAMES,
};
use libretrans_core::state::{MultiTrackSessionState, SessionState};
use libretrans_core::types::{ItemId, Millis, MonoF32At16k, ResponseId};
use libretrans_core::watermark::{PostMixWatermarker, ProvenancePayload};

use crate::defaults;

pub struct NativeSession {
    pub state: SessionState,
    pub multi_track: MultiTrackSessionState,
    pub speakers: SpeakerRegistry,
    pub spatial_mixer: SpatialMixer,
    pub watermarker: PostMixWatermarker,
    pub aec: SpeakerEchoCanceller,
    pub render_scratch: Vec<f32>,
    pub eou: EouConfig,
    pub bt_policy: BluetoothRoutingPolicy,
    pub chunker: ClauseChunker,
    pub stabilizer: PrefixStabilizer,
    pub sentence_only_clauses: bool,
    pub enable_post_vad_agc: bool,
    pub active_played_ms: Option<Arc<std::sync::atomic::AtomicU64>>,
    pub sme2_stack: Option<Sme2ExecuTorchStack>,
    sme2_config: Option<Sme2ExecuTorchConfig>,
    pub last_word_spans: Vec<WordAudioSpan>,
    pub last_word_spans_sr: u32,
    prev_focused_track: Option<u32>,
}

impl NativeSession {
    pub fn new(
        enable_sme2: bool,
        isa_override: Option<&str>,
        pte_dir: Option<&str>,
        arena_bytes: usize,
    ) -> Self {
        let mut state = SessionState::new();
        let _ = state.activate(Millis::zero());

        let sme2_config = if enable_sme2 {
            let mut cfg = Sme2ExecuTorchConfig::default();
            cfg.enabled = true;
            cfg.isa_override = isa_override.and_then(ArmIsaLevel::parse);
            if let Some(dir) = pte_dir {
                if !dir.trim().is_empty() {
                    cfg.pte_program_dir = dir.trim().to_string();
                }
            }
            if arena_bytes > 0 {
                cfg.arena_bytes = arena_bytes;
            }
            Some(cfg)
        } else {
            None
        };

        Self {
            state,
            multi_track: MultiTrackSessionState::default(),
            speakers: SpeakerRegistry::default(),
            spatial_mixer: SpatialMixer::new(),
            watermarker: PostMixWatermarker::default(),
            aec: SpeakerEchoCanceller::new(),
            render_scratch: vec![0.0_f32; MIXER_BLOCK_FRAMES * 2],
            eou: EouConfig::default(),
            bt_policy: BluetoothRoutingPolicy::default(),
            chunker: ClauseChunker::default_mobile(),
            stabilizer: PrefixStabilizer::new(),
            sentence_only_clauses: false,
            enable_post_vad_agc: true,
            active_played_ms: None,
            sme2_stack: None,
            sme2_config,
            last_word_spans: Vec::new(),
            last_word_spans_sr: defaults::alignment::DEFAULT_SAMPLE_RATE,
            prev_focused_track: None,
        }
    }

    pub fn configure(
        &mut self,
        eagerness: &str,
        min_delay_ms: u32,
        max_delay_ms: u32,
        hard_cap_ms: u32,
        clause_min_words: usize,
        sentence_only: bool,
        enable_agc: bool,
        bt_profile: &str,
        allow_sco_fallback: bool,
        enable_aec: bool,
    ) {
        if let Some(e) = Eagerness::parse(eagerness) {
            let (p_thresh, def_min, def_max) = e.triple();
            self.eou.p_threshold = p_thresh;
            self.eou.min_delay_ms = if min_delay_ms > 0 { min_delay_ms } else { def_min };
            self.eou.max_delay_ms = if max_delay_ms > 0 { max_delay_ms } else { def_max };
        } else {
            if min_delay_ms > 0 {
                self.eou.min_delay_ms = min_delay_ms;
            }
            if max_delay_ms > 0 {
                self.eou.max_delay_ms = max_delay_ms;
            }
        }
        if hard_cap_ms > 0 {
            self.eou.silence_hard_cap_ms = hard_cap_ms;
        }
        self.eou.fusion_rule = FusionRule::Gated;
        self.sentence_only_clauses = sentence_only;
        let effective_words = if sentence_only {
            usize::MAX / 4
        } else {
            clause_min_words.max(1)
        };
        self.chunker = ClauseChunker::new(effective_words);
        self.multi_track.set_clause_min_words(effective_words);
        self.enable_post_vad_agc = enable_agc;
        if let Some(p) = BluetoothAudioProfile::parse(bt_profile) {
            self.bt_policy.preferred = p;
        }
        self.bt_policy.allow_sco_fallback = allow_sco_fallback;
        self.bt_policy.enable_aec = enable_aec;
    }

    pub fn process_vad_agc(&self, samples: &[f32], speech_active: bool) -> Vec<f32> {
        apply_speech_only_agc(samples, speech_active && self.enable_post_vad_agc)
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
            finite_f32(prob),
            delay,
            suppress
        )
    }

    pub fn negotiate_bt_json(&self, peer_le_audio: bool, has_nearby_peer: bool) -> String {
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

    pub fn on_vad_speech_started_json(
        &mut self,
        item_id: &str,
        audio_start_ms: u64,
        current_played_ms: u64,
    ) -> String {
        if let Some(counter) = self.active_played_ms.as_ref() {
            counter.store(current_played_ms, Ordering::Release);
        }
        let barge = self
            .state
            .on_vad_speech_started(ItemId::new(item_id), Millis(audio_start_ms))
            .ok()
            .flatten();
        let epoch = self.state.last_epoch.raw();
        if let Some((cancelled_id, played_ms)) = barge {
            self.active_played_ms = None;
            let truncated = truncate_spans_at_ms_with_sr(
                &self.last_word_spans,
                played_ms,
                self.last_word_spans_sr,
            );
            self.last_word_spans = truncated;
            format!(
                "{{\"barge_in\":true,\"cancelled_response_id\":\"{}\",\"played_ms\":{},\"epoch\":{}}}",
                escape_json(cancelled_id.as_str()),
                played_ms,
                epoch
            )
        } else {
            format!(
                "{{\"barge_in\":false,\"cancelled_response_id\":\"\",\"played_ms\":0,\"epoch\":{}}}",
                epoch
            )
        }
    }

    pub fn on_vad_speech_stopped(&mut self, item_id: &str, audio_end_ms: u64) -> u64 {
        let _ = self
            .state
            .on_vad_speech_stopped(ItemId::new(item_id), Millis(audio_end_ms));
        self.state.last_epoch.raw()
    }

    pub fn begin_response_streaming(&mut self, resp_id: &str, item_id: &str) -> u64 {
        if self
            .state
            .resp_promote_or_create(ResponseId::new(resp_id), ItemId::new(item_id))
            .is_ok()
        {
            if let Ok(counter) = self.state.resp_advance_streaming() {
                self.active_played_ms = Some(counter);
            }
        }
        self.state.last_epoch.raw()
    }

    pub fn retire_response(&mut self) -> u64 {
        self.active_played_ms = None;
        let _ = self.state.resp_retire();
        self.state.last_epoch.raw()
    }

    pub fn execute_offline_turn_json(
        &mut self,
        pcm16k: &[f32],
        src_lang: &str,
        tgt_lang: &str,
        transcript_hint: Option<&str>,
        thermal_level: i32,
    ) -> String {
        if self.sme2_stack.is_none() {
            if let Some(cfg) = self.sme2_config.clone() {
                self.sme2_stack = Sme2ExecuTorchStack::new(cfg).ok();
            }
        }
        let Some(stack) = self.sme2_stack.as_mut() else {
            return "{\"ok\":false,\"error\":\"sme2_stack_disabled\"}".to_string();
        };
        let normalized = apply_speech_only_agc(pcm16k, self.enable_post_vad_agc);
        let mut req = TranslationRequest::new(src_lang, tgt_lang, MonoF32At16k::new(normalized));
        req.transcript_hint = transcript_hint
            .filter(|s| !s.trim().is_empty())
            .map(normalize_asr_casing);
        req.bt_policy = self.bt_policy.clone();
        req.thermal = match thermal_level {
            0 => ThermalStatus::Nominal,
            1 => ThermalStatus::Fair,
            2 => ThermalStatus::Serious,
            _ => ThermalStatus::Critical,
        };
        match stack.translate_turn(&req) {
            Ok(out) => {
                let spans = stack.last_word_spans().to_vec();
                self.last_word_spans = spans.clone();
                let isa = stack.active_isa();
                let dispatch = stack.last_dispatch();
                let enc_kernel = isa.select_encoder_kernel().name();
                let dec_kernel = isa.select_decoder_kernel().name();
                format!(
                    "{{\"ok\":true,\"source_transcript\":\"{}\",\"translated_text\":\"{}\",\"bailed_backchannel\":{},\"eou_prob\":{:.4},\"committed_delay_ms\":{},\"isa\":\"{}\",\"encoder_kernel\":\"{}\",\"decoder_kernel\":\"{}\",\"threads\":{},\"thermal_throttled\":{},\"vad_ms\":{},\"stt_ms\":{},\"eou_ms\":{},\"translation_ms\":{},\"tts_first_chunk_ms\":{},\"first_audio_ms\":{},\"total_ms\":{},\"peak_ram_mb\":{},\"epoch\":{},\"word_spans\":{}}}",
                    escape_json(&out.source_transcript),
                    escape_json(&out.translated_text),
                    out.bailed_backchannel,
                    finite_f32(out.eou_probability),
                    out.committed_delay_ms.raw(),
                    isa.as_str(),
                    enc_kernel,
                    dec_kernel,
                    dispatch.threads,
                    out.metrics.thermal_throttled,
                    out.metrics.vad_ms,
                    out.metrics.stt_ms,
                    out.metrics.eou_ms,
                    out.metrics.translation_ms,
                    out.metrics.tts_first_chunk_ms,
                    out.metrics.first_audio_ms,
                    out.metrics.total_ms,
                    out.metrics.peak_ram_mb,
                    self.state.last_epoch.raw(),
                    word_spans_to_json(&spans),
                )
            }
            Err(err) => {
                format!("{{\"ok\":false,\"error\":\"{}\"}}", escape_json(&err.to_string()))
            }
        }
    }

    pub fn assign_speaker_json(
        &mut self,
        embedding: &[f32],
        pcm16k_for_f0: &[f32],
        doa_hint_deg: f32,
        doa_conf: f32,
    ) -> String {
        self.assign_speaker_with_quality_json(
            embedding,
            pcm16k_for_f0,
            ((pcm16k_for_f0.len() as u64) * 1000 / 16_000).clamp(400, 12_000) as u32,
            20.0,
            0.0,
            doa_hint_deg,
            doa_conf,
        )
    }

    pub fn assign_speaker_with_quality_json(
        &mut self,
        embedding: &[f32],
        pcm16k_for_f0: &[f32],
        speech_ms: u32,
        snr_db: f32,
        overlap_ratio: f32,
        doa_hint_deg: f32,
        doa_conf: f32,
    ) -> String {
        let f0 = estimate_f0_hz(pcm16k_for_f0);
        let safe_conf = finite_f32(doa_conf);
        let hint = if safe_conf > 0.0 && doa_hint_deg.is_finite() {
            Some(doa_hint_deg)
        } else {
            None
        };
        let res = self.speakers.assign_or_create_with_quality(
            embedding,
            f0,
            speech_ms,
            snr_db,
            overlap_ratio,
            hint,
            safe_conf,
        );
        Self::speaker_assignment_to_json(&res)
    }

    pub fn create_explicit_speaker_json(
        &mut self,
        embedding: &[f32],
        pcm16k_for_f0: &[f32],
        doa_hint_deg: f32,
        doa_conf: f32,
    ) -> String {
        let f0 = estimate_f0_hz(pcm16k_for_f0);
        let safe_conf = finite_f32(doa_conf);
        let hint = if safe_conf > 0.0 && doa_hint_deg.is_finite() {
            Some(doa_hint_deg)
        } else {
            None
        };
        let res = self
            .speakers
            .create_explicit_speaker(embedding, f0, hint, safe_conf);
        Self::speaker_assignment_to_json(&res)
    }

    fn speaker_assignment_to_json(res: &libretrans_core::spatial::SpeakerAssignment) -> String {
        let alt_json = match res.alt_azimuth_deg {
            Some(a) if a.is_finite() => format!("{:.2}", a),
            _ => "null".to_string(),
        };
        let match_id = match res.possible_match_speaker_id {
            Some(id) => id as i32,
            None => -1,
        };
        format!(
            "{{\"speaker_id\":{},\"is_new\":{},\"azimuth_deg\":{:.2},\"uncertainty_deg\":{:.1},\"has_direction\":{},\"alt_azimuth_deg\":{},\"seat_label\":\"{}\",\"cosine_similarity\":{:.4},\"f0_hz\":{:.1},\"voice_slot\":{},\"possible_match_speaker_id\":{},\"possible_match_similarity\":{:.4},\"possible_match_confidence\":{:.4}}}",
            res.speaker_id,
            res.is_new,
            finite_f32(res.azimuth_deg),
            finite_f32(res.uncertainty_deg),
            res.has_direction,
            alt_json,
            res.seat_label,
            finite_f32(res.cosine_similarity),
            finite_f32(res.median_f0_hz),
            res.voice_slot,
            match_id,
            finite_f32(res.possible_match_similarity),
            finite_f32(res.possible_match_confidence)
        )
    }

    pub fn set_speaker_embedding_profile(&mut self, profile: &str) {
        self.speakers.set_embedding_profile(profile);
    }

    pub fn mark_speakers_different(&mut self, a_id: u32, b_id: u32) -> bool {
        self.speakers.mark_speakers_different(a_id, b_id)
    }

    pub fn undo_last_speaker_merge_json(&mut self) -> String {
        match self.speakers.undo_last_merge() {
            Some((from_id, into_id)) => {
                if let Some(prev_focus) = self.prev_focused_track.take() {
                    if self.speakers.contains_speaker(prev_focus) {
                        self.spatial_mixer.set_focus_track(Some(prev_focus));
                    }
                }
                format!(
                    "{{\"ok\":true,\"restored_speaker_id\":{},\"target_speaker_id\":{}}}",
                    from_id, into_id
                )
            }
            None => "{\"ok\":false,\"restored_speaker_id\":-1,\"target_speaker_id\":-1}".to_string(),
        }
    }

    pub fn merge_speakers(&mut self, from_id: u32, into_id: u32) -> bool {
        let prev_focus = self.spatial_mixer.focused_track();
        let merged = self.speakers.merge_speakers(from_id, into_id);
        if merged {
            self.prev_focused_track = prev_focus;
            self.spatial_mixer.barge_in_track(from_id);
            self.multi_track.remove_track(from_id);
            if prev_focus == Some(from_id) {
                self.spatial_mixer.set_focus_track(Some(into_id));
            }
        }
        merged
    }

    pub fn forget_speaker(&mut self, speaker_id: u32) -> bool {
        let removed = self.speakers.forget_speaker(speaker_id);
        if removed {
            if self.prev_focused_track == Some(speaker_id) {
                self.prev_focused_track = None;
            }
            self.spatial_mixer.forget_track(speaker_id);
            self.multi_track.remove_track(speaker_id);
            if self.spatial_mixer.focused_track() == Some(speaker_id) {
                self.spatial_mixer.set_focus_track(None);
            }
        }
        removed
    }

    pub fn set_spatial_config(&mut self, policy: &str, spatial_bypass: bool, watermark_enabled: bool) {
        self.spatial_mixer.set_policy(PriorityPolicy::parse(policy));
        self.spatial_mixer.set_spatial_bypass(spatial_bypass);
        self.watermarker.set_enabled(watermark_enabled);
    }

    pub fn set_focus_track(&mut self, track_id: i32) {
        if track_id < 0 {
            self.spatial_mixer.set_focus_track(None);
        } else if self.speakers.contains_speaker(track_id as u32) {
            self.spatial_mixer.set_focus_track(Some(track_id as u32));
        }
    }

    pub fn push_track_pcm24k(
        &mut self,
        track_id: u32,
        epoch: u64,
        pcm24k: &[f32],
        azimuth_deg: f32,
        cloned: bool,
        offline: bool,
        speaker_id: u8,
    ) {
        self.watermarker.set_payload(ProvenancePayload {
            cloned,
            offline,
            speaker_id,
        });
        self.spatial_mixer
            .push_pcm24k_mono(track_id, epoch, pcm24k, azimuth_deg);
    }

    pub fn render_spatial_block_48k(&mut self, sample_count: usize) -> String {
        if !self.spatial_mixer.has_active_audio() {
            return "{\"has_active\":false,\"tracks\":[]}".to_string();
        }
        let len = sample_count.max(2) & !1usize;
        if self.render_scratch.len() != len {
            self.render_scratch.resize(len, 0.0);
        }
        let snaps = self.spatial_mixer.render_block_48k_f32(&mut self.render_scratch);
        let has_active = self.spatial_mixer.has_active_audio()
            || self.render_scratch.iter().any(|&v| v.abs() > 1e-5);
        if has_active {
            self.watermarker.embed_stereo_block(&mut self.render_scratch);
            self.aec.feed_far_end_stereo_48k(&self.render_scratch);
        }
        let wm_u16 = self.watermarker.current_payload_u16();
        let mut tracks_json = String::from("[");
        for (i, s) in snaps.iter().enumerate() {
            if i > 0 {
                tracks_json.push(',');
            }
            tracks_json.push_str(&format!(
                "{{\"track_id\":{},\"played_ms\":{},\"remaining_ms\":{},\"azimuth_deg\":{:.1},\"active\":{},\"waiting_for_turn\":{}}}",
                s.track_id,
                s.played_ms,
                s.remaining_ms,
                finite_f32(s.azimuth_deg),
                s.active,
                s.waiting_for_turn
            ));
        }
        tracks_json.push(']');
        format!(
            "{{\"has_active\":{},\"watermark_u16\":{},\"tracks\":{}}}",
            has_active, wm_u16, tracks_json
        )
    }

    pub fn barge_in_track(&mut self, track_id: u32) -> u64 {
        self.spatial_mixer.barge_in_track(track_id)
    }

    pub fn stop_spatial_mixer(&mut self) {
        self.spatial_mixer.stop_all_immediate();
        self.watermarker.reset();
    }

    pub fn aec_feed_far_end_16k(&mut self, samples: &[f32]) {
        self.aec.feed_far_end_16k(samples);
    }

    pub fn aec_process_near_end_16k(&mut self, mic: &mut [f32]) -> AecMetrics {
        self.aec.process_near_end_16k(mic)
    }

    pub fn aec_reset(&mut self) {
        self.aec.reset();
    }

    pub fn feed_track_clause_chunker(&mut self, track_id: u32, delta: &str) -> String {
        self.multi_track
            .track_mut(track_id)
            .chunker
            .feed(delta)
            .join("\n")
    }

    pub fn flush_track_clause_chunker(&mut self, track_id: u32) -> String {
        self.multi_track
            .track_mut(track_id)
            .chunker
            .take_flush()
            .unwrap_or_default()
    }

    pub fn reset_speakers(&mut self) {
        self.speakers.clear();
        self.multi_track.clear();
        self.spatial_mixer.reset();
        self.watermarker.reset();
        self.prev_focused_track = None;
    }
}

pub fn finite_f32(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

pub fn estimate_doa_48k_json(left: &[f32], right: &[f32], mic_spacing_m: f32) -> String {
    let est = band_limited_gcc_phat_doa_48k(left, right, mic_spacing_m);
    let alt_json = match est.alt_azimuth_deg {
        Some(a) if a.is_finite() => format!("{:.2}", a),
        _ => "null".to_string(),
    };
    format!(
        "{{\"azimuth_deg\":{:.2},\"confidence\":{:.4},\"uncertainty_deg\":{:.1},\"alt_azimuth_deg\":{},\"tdoa_us\":{:.1},\"channels_independent\":{}}}",
        finite_f32(est.azimuth_deg),
        finite_f32(est.confidence),
        finite_f32(est.uncertainty_deg),
        alt_json,
        finite_f32(est.tdoa_us),
        est.channels_independent
    )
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
        || rms < defaults::agc::MIN_SPEECH_RMS
        || peak < defaults::agc::MIN_SPEECH_RMS
    {
        return samples
            .iter()
            .map(|&s| if s.is_finite() { s } else { 0.0 })
            .collect();
    }
    let desired = defaults::agc::TARGET_RMS / rms;
    let peak_limited = defaults::agc::PEAK_CEILING / peak;
    let gain = desired
        .min(peak_limited)
        .clamp(defaults::agc::MIN_GAIN, defaults::agc::MAX_GAIN);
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
        || (upper_count as f32 / alpha_count as f32) <= defaults::casing::UPPERCASE_RATIO_THRESHOLD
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
        defaults::alignment::DEFAULT_SAMPLE_RATE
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
            Some('.' | '!' | '?' | '。' | '！' | '？') => defaults::alignment::STRONG_PUNCT_PAUSE_WEIGHT,
            Some(',' | ';' | ':' | '，' | '；') => defaults::alignment::SOFT_PUNCT_PAUSE_WEIGHT,
            _ => 0.0,
        };
        let wt = defaults::alignment::BASE_WORD_WEIGHT + chars * defaults::alignment::CHAR_WEIGHT + punct_pause;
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
        let start_sample = (start_ms.saturating_mul(sr as u64) / 1000).min(usize::MAX as u64) as usize;
        let end_sample = (end_ms.saturating_mul(sr as u64) / 1000).min(usize::MAX as u64) as usize;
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

pub fn truncate_spans_at_ms(spans: &[WordAudioSpan], played_ms: u64) -> Vec<WordAudioSpan> {
    truncate_spans_at_ms_with_sr(spans, played_ms, defaults::alignment::DEFAULT_SAMPLE_RATE)
}

pub fn truncate_spans_at_ms_with_sr(
    spans: &[WordAudioSpan],
    played_ms: u64,
    sample_rate: u32,
) -> Vec<WordAudioSpan> {
    if played_ms == 0 || spans.is_empty() {
        return Vec::new();
    }
    let sr = if sample_rate == 0 {
        defaults::alignment::DEFAULT_SAMPLE_RATE
    } else {
        sample_rate
    };
    let cut_sample = (played_ms.saturating_mul(sr as u64) / 1000).min(usize::MAX as u64) as usize;
    let mut truncated_spans = Vec::with_capacity(spans.len());
    for span in spans {
        if span.start_ms >= played_ms {
            break;
        }
        if span.end_ms <= played_ms {
            truncated_spans.push(span.clone());
        } else {
            let mut clipped = span.clone();
            clipped.end_ms = played_ms;
            clipped.end_sample = cut_sample.min(span.end_sample).max(span.start_sample);
            truncated_spans.push(clipped);
            break;
        }
    }
    truncated_spans
}

pub fn detect_host_capabilities_json() -> String {
    let isa = ArmIsaLevel::detect_host();
    let enc = isa.select_encoder_kernel();
    let dec = isa.select_decoder_kernel();
    let chain: Vec<&str> = isa.fallback_chain().into_iter().map(|i| i.as_str()).collect();
    format!(
        "{{\"isa\":\"{}\",\"tile_bytes\":{},\"encoder_kernel\":\"{}\",\"decoder_kernel\":\"{}\",\"fallback_chain\":[{}]}}",
        isa.as_str(),
        isa.tile_width_bytes(),
        enc.name(),
        dec.name(),
        chain
            .iter()
            .map(|c| format!("\"{}\"", c))
            .collect::<Vec<_>>()
            .join(",")
    )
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
