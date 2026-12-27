use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use libretrans_core::audio::{peak_amplitude, rms_energy, BluetoothAudioProfile};
use libretrans_core::chunker::ClauseChunker;
use libretrans_core::defaults as core_defaults;
use libretrans_core::pipeline::{
    AcceleratorTarget, PipelineError, PipelineMetrics, QuantizationProfile, StackCapabilities,
    StackKind, StackStageSummary, ThermalStatus, TranslationRequest, TranslationStack, TurnOutput,
};
use libretrans_core::runtime::{
    dispatch_real_turn, real_inference_enabled, RealWorkerClient,
};
use libretrans_core::state::SessionState;
use libretrans_core::types::{DurationMs, ItemId, Millis, MonoF32At24k, ResponseId};

use crate::codec::{MimiRvqCodec, RvqRingBuffer};
use crate::defaults::{self, OPT_IN_ENV, STACK_ID};
use crate::multistream::{validate_cfg_scale, MultistreamDecoder, MultistreamFrame};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum HibikiVariant {
    #[default]
    Hibiki1BMobile,
    Hibiki2BHighFidelity,
}

impl HibikiVariant {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Hibiki1BMobile => defaults::VARIANT_1B_ID,
            Self::Hibiki2BHighFidelity => defaults::VARIANT_2B_ID,
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "1b" | "hibiki-1b" | "hibiki-1b-mobile" | "mobile" => Some(Self::Hibiki1BMobile),
            "2b" | "hibiki-2b" | "hibiki-2b-high-fidelity" | "high-fidelity" => {
                Some(Self::Hibiki2BHighFidelity)
            }
            _ => None,
        }
    }

    pub fn estimated_ram_mb(self) -> u32 {
        match self {
            Self::Hibiki1BMobile => defaults::CAP_ESTIMATED_RAM_MB,
            Self::Hibiki2BHighFidelity => defaults::CAP_HIBIKI_2B_RAM_MB,
        }
    }

    pub fn step_latency_ms(self) -> u32 {
        match self {
            Self::Hibiki1BMobile => defaults::HIBIKI_1B_STEP_MS,
            Self::Hibiki2BHighFidelity => defaults::HIBIKI_2B_STEP_MS,
        }
    }
}

pub fn is_enabled_in_env() -> bool {
    if core_defaults::env_flag_enabled(OPT_IN_ENV) {
        return true;
    }
    std::env::var(core_defaults::env::LIBRETRANS_STACK)
        .ok()
        .and_then(|v| StackKind::parse(&v))
        .map(|k| k == StackKind::AltHibikiS2s)
        .unwrap_or(false)
}

pub fn is_supported_language_pair(source: &str, target: &str) -> bool {
    let src = source.trim().to_ascii_lowercase();
    let tgt = target.trim().to_ascii_lowercase();
    if src == tgt {
        return false;
    }
    let hub = defaults::PRIMARY_HUB_LANG;
    if src == hub && defaults::SUPPORTED_PAIR_LANGUAGES.contains(&tgt.as_str()) {
        return true;
    }
    if tgt == hub && defaults::SUPPORTED_PAIR_LANGUAGES.contains(&src.as_str()) {
        return true;
    }
    false
}

pub fn supported_language_pairs() -> Vec<(&'static str, &'static str)> {
    let mut pairs = Vec::with_capacity(defaults::SUPPORTED_PAIR_LANGUAGES.len() * 2);
    for &lang in defaults::SUPPORTED_PAIR_LANGUAGES {
        pairs.push((defaults::PRIMARY_HUB_LANG, lang));
        pairs.push((lang, defaults::PRIMARY_HUB_LANG));
    }
    pairs
}

#[derive(Clone, Debug, PartialEq)]
pub struct HibikiS2sConfig {
    pub enabled: bool,
    pub model_variant: HibikiVariant,
    pub frame_rate_hz: f32,
    pub rvq_codebooks: usize,
    pub cfg_scale: f32,
    pub delay_frames: usize,
}

impl Default for HibikiS2sConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            model_variant: HibikiVariant::Hibiki1BMobile,
            frame_rate_hz: defaults::DEFAULT_FRAME_RATE_HZ,
            rvq_codebooks: defaults::DEFAULT_RVQ_CODEBOOKS,
            cfg_scale: defaults::DEFAULT_CFG_SCALE,
            delay_frames: defaults::DEFAULT_DELAY_FRAMES,
        }
    }
}

impl HibikiS2sConfig {
    pub fn from_env() -> Self {
        let mut cfg = Self {
            enabled: is_enabled_in_env(),
            ..Self::default()
        };
        if let Ok(raw) = std::env::var(defaults::ENV_VARIANT) {
            if let Some(variant) = HibikiVariant::parse(&raw) {
                cfg.model_variant = variant;
            }
        }
        if let Ok(raw) = std::env::var(defaults::ENV_CFG_SCALE) {
            if let Ok(val) = raw.trim().parse::<f32>() {
                cfg.cfg_scale = val;
            }
        }
        if let Ok(raw) = std::env::var(defaults::ENV_DELAY_FRAMES) {
            if let Ok(val) = raw.trim().parse::<usize>() {
                cfg.delay_frames = val;
            }
        }
        if let Ok(raw) = std::env::var(defaults::ENV_RVQ_CODEBOOKS) {
            if let Ok(val) = raw.trim().parse::<usize>() {
                cfg.rvq_codebooks = val;
            }
        }
        cfg
    }

    fn validate(&self) -> Result<(), PipelineError> {
        if !self.frame_rate_hz.is_finite()
            || self.frame_rate_hz < defaults::MIN_FRAME_RATE_HZ
            || self.frame_rate_hz > defaults::MAX_FRAME_RATE_HZ
        {
            return Err(PipelineError::InvalidConfig(format!(
                "frame_rate_hz {} out of range {}..={}",
                self.frame_rate_hz,
                defaults::MIN_FRAME_RATE_HZ,
                defaults::MAX_FRAME_RATE_HZ
            )));
        }
        if self.rvq_codebooks < defaults::MIN_RVQ_CODEBOOKS
            || self.rvq_codebooks > defaults::MAX_RVQ_CODEBOOKS
        {
            return Err(PipelineError::InvalidConfig(format!(
                "rvq_codebooks {} out of range {}..={}",
                self.rvq_codebooks,
                defaults::MIN_RVQ_CODEBOOKS,
                defaults::MAX_RVQ_CODEBOOKS
            )));
        }
        validate_cfg_scale(self.cfg_scale)?;
        if self.delay_frames < defaults::MIN_DELAY_FRAMES
            || self.delay_frames > defaults::MAX_DELAY_FRAMES
        {
            return Err(PipelineError::InvalidConfig(format!(
                "delay_frames {} out of range {}..={}",
                self.delay_frames,
                defaults::MIN_DELAY_FRAMES,
                defaults::MAX_DELAY_FRAMES
            )));
        }
        Ok(())
    }
}

pub struct HibikiS2sStack {
    cfg: HibikiS2sConfig,
    codec: MimiRvqCodec,
    decoder: MultistreamDecoder,
    rvq_ring: RvqRingBuffer,
    chunker: ClauseChunker,
    state: SessionState,
    active_played_ms: Option<Arc<AtomicU64>>,
    turn_counter: u64,
    stream_frame_idx: u64,
    last_flushed_frames: usize,
    last_effective_delay_frames: usize,
    worker: Option<RealWorkerClient>,
}

impl HibikiS2sStack {
    pub fn new(cfg: HibikiS2sConfig) -> Result<Self, PipelineError> {
        if !cfg.enabled {
            return Err(PipelineError::Disabled {
                stack: STACK_ID,
                env_var: OPT_IN_ENV,
            });
        }
        cfg.validate()?;

        let mut state = SessionState::new();
        let _ = state.activate(Millis::zero());

        let codec = MimiRvqCodec::new(cfg.frame_rate_hz, cfg.rvq_codebooks);
        let decoder = MultistreamDecoder::new(cfg.rvq_codebooks, cfg.cfg_scale, cfg.delay_frames);
        let delay_frames = cfg.delay_frames;
        let worker = if real_inference_enabled() {
            Some(RealWorkerClient::new(StackKind::AltHibikiS2s))
        } else {
            None
        };

        Ok(Self {
            cfg,
            codec,
            decoder,
            rvq_ring: RvqRingBuffer::new(defaults::RVQ_RING_CAPACITY_FRAMES),
            chunker: ClauseChunker::new(defaults::MIN_CLAUSE_WORDS),
            state,
            active_played_ms: None,
            turn_counter: 0,
            stream_frame_idx: 0,
            last_flushed_frames: 0,
            last_effective_delay_frames: delay_frames,
            worker,
        })
    }

    pub fn from_env() -> Result<Self, PipelineError> {
        Self::new(HibikiS2sConfig::from_env())
    }

    pub fn capabilities_descriptor() -> StackCapabilities {
        StackCapabilities {
            kind: StackKind::AltHibikiS2s,
            enabled_by_default: false,
            accelerator: AcceleratorTarget::AppleNeuralEngine,
            quantization: QuantizationProfile::Int8BackboneFp16Rvq,
            streaming_stt: true,
            unified_speech_to_speech: true,
            supports_voice_cloning: true,
            supports_barge_in: true,
            preferred_bluetooth: BluetoothAudioProfile::AsymmetricPhoneMicA2dpOut,
            estimated_ram_mb: defaults::CAP_ESTIMATED_RAM_MB,
            estimated_first_audio_ms: defaults::CAP_ESTIMATED_FIRST_AUDIO_MS,
            estimated_power_watts: defaults::CAP_ESTIMATED_POWER_WATTS,
            stages: StackStageSummary {
                vad: defaults::STAGE_VAD,
                stt: defaults::STAGE_STT,
                turn_taking: defaults::STAGE_TURN_TAKING,
                translation: defaults::STAGE_TRANSLATION,
                tts: defaults::STAGE_TTS,
            },
        }
    }

    pub fn set_cfg_scale(&mut self, cfg_scale: f32) -> Result<(), PipelineError> {
        self.decoder.set_cfg_scale(cfg_scale)?;
        self.cfg.cfg_scale = cfg_scale;
        Ok(())
    }

    pub fn config(&self) -> &HibikiS2sConfig {
        &self.cfg
    }

    pub fn effective_delay_frames(&self) -> usize {
        self.last_effective_delay_frames
    }

    pub fn pending_rvq_frames(&self) -> usize {
        self.rvq_ring.len()
    }

    pub fn last_flushed_frames(&self) -> usize {
        self.last_flushed_frames
    }

    pub fn session_state(&self) -> &SessionState {
        &self.state
    }

    pub fn begin_streaming_turn(
        &mut self,
        source_lang: &str,
        target_lang: &str,
        thermal: ThermalStatus,
    ) -> Result<(), PipelineError> {
        if !self.cfg.enabled {
            return Err(PipelineError::Disabled {
                stack: STACK_ID,
                env_var: OPT_IN_ENV,
            });
        }
        if !is_supported_language_pair(source_lang, target_lang) {
            return Err(PipelineError::UnsupportedLanguagePair {
                source: source_lang.trim().to_ascii_lowercase(),
                target: target_lang.trim().to_ascii_lowercase(),
            });
        }
        self.turn_counter += 1;
        let item_id = ItemId::new(format!("hibiki_item_{}", self.turn_counter));
        let resp_id = ResponseId::new(format!("hibiki_resp_{}", self.turn_counter));

        let _ = self.state.on_vad_speech_started(item_id.clone(), Millis::zero());
        let _ = self.state.on_vad_speech_stopped(item_id.clone(), Millis::zero());
        let _ = self.state.resp_promote_or_create(resp_id, item_id);
        let played = self
            .state
            .resp_advance_streaming()
            .map_err(|_| PipelineError::BargeInInterrupted)?;
        self.active_played_ms = Some(played);

        self.decoder.reset();
        self.last_effective_delay_frames = self.decoder.update_thermal(thermal);
        self.stream_frame_idx = 0;
        self.rvq_ring.flush_immediate();
        Ok(())
    }

    pub fn push_input_frame(
        &mut self,
        samples_16k: &[f32],
        inner_monologue_token: Option<String>,
    ) -> Result<MultistreamFrame, PipelineError> {
        if self.active_played_ms.is_none() {
            return Err(PipelineError::BargeInInterrupted);
        }
        let encoded = self.codec.encode_frame(self.stream_frame_idx, samples_16k);
        self.stream_frame_idx += 1;
        let ms_frame = self.decoder.step(&encoded, inner_monologue_token);
        if self.decoder.scheduler().should_emit_target(ms_frame.frame_idx) {
            self.rvq_ring
                .push(ms_frame.frame_idx, ms_frame.tgt_rvq_tokens.clone(), encoded.pitch_hz);
        }
        Ok(ms_frame)
    }

    pub fn pop_output_frame_24k(&mut self) -> Option<MonoF32At24k> {
        let entry = self.rvq_ring.pop()?;
        let prosody_w = self.decoder.prosody_preservation_weight();
        let pcm = self
            .codec
            .decode_frame(&entry.tokens, prosody_w, entry.source_pitch_hz);
        let out = MonoF32At24k::new(pcm);
        if let Some(played) = &self.active_played_ms {
            played.fetch_add(out.duration_ms().raw(), Ordering::AcqRel);
        }
        Some(out)
    }

    fn build_inner_monologue_tokens(
        &self,
        source_text: &str,
        source_lang: &str,
        target_lang: &str,
    ) -> (String, Vec<String>) {
        let translated = format!("[{source_lang}:{target_lang}] {source_text}");
        let tokens: Vec<String> = translated
            .split_whitespace()
            .map(|w| w.to_string())
            .collect();
        (translated, tokens)
    }
}

impl TranslationStack for HibikiS2sStack {
    fn kind(&self) -> StackKind {
        StackKind::AltHibikiS2s
    }

    fn capabilities(&self) -> StackCapabilities {
        Self::capabilities_descriptor()
    }

    fn is_enabled(&self) -> bool {
        self.cfg.enabled
    }

    fn translate_turn(&mut self, req: &TranslationRequest) -> Result<TurnOutput, PipelineError> {
        if !self.cfg.enabled {
            return Err(PipelineError::Disabled {
                stack: STACK_ID,
                env_var: OPT_IN_ENV,
            });
        }
        if !is_supported_language_pair(req.source_lang.as_str(), req.target_lang.as_str()) {
            return Err(PipelineError::UnsupportedLanguagePair {
                source: req.source_lang.as_str().to_string(),
                target: req.target_lang.as_str().to_string(),
            });
        }
        if let Some(worker) = self.worker.as_mut() {
            let cfg_s = format!("{:.2}", self.cfg.cfg_scale);
            let var_s = self.cfg.model_variant.as_str();
            let extra = [("cfg_scale", cfg_s.as_str()), ("variant", var_s)];
            return dispatch_real_turn(
                worker,
                StackKind::AltHibikiS2s,
                &mut self.state,
                &mut self.turn_counter,
                req,
                &extra,
            );
        }

        let dur_ms = req.audio.duration_ms().raw();
        if dur_ms < core_defaults::vad::MIN_SPEECH_MS {
            return Err(PipelineError::AudioTooShort {
                ms: dur_ms,
                min_ms: core_defaults::vad::MIN_SPEECH_MS,
            });
        }

        self.turn_counter += 1;
        let item_id = ItemId::new(format!("hibiki_item_{}", self.turn_counter));
        let resp_id = ResponseId::new(format!("hibiki_resp_{}", self.turn_counter));

        let _ = self
            .state
            .on_vad_speech_started(item_id.clone(), Millis::zero());
        let _ = self
            .state
            .on_vad_speech_stopped(item_id.clone(), Millis(dur_ms));

        let negotiated_bt = req
            .bt_policy
            .negotiate(req.peer_supports_le_audio, req.has_nearby_peer);

        let peak = peak_amplitude(req.audio.samples());
        let rms = rms_energy(req.audio.samples());
        let hint = req
            .transcript_hint
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());

        if peak < core_defaults::stt::SILENCE_PEAK_THRESHOLD
            && rms < defaults::MIN_SPEECH_RMS_FOR_TURN
            && hint.is_none()
        {
            let _ = self.state.resp_retire();
            return Ok(TurnOutput {
                stack: self.kind(),
                source_transcript: String::new(),
                translated_text: String::new(),
                emitted_clauses: Vec::new(),
                audio_24k: MonoF32At24k::default(),
                eou_probability: defaults::EOU_SILENT_PROBABILITY,
                committed_delay_ms: DurationMs::zero(),
                negotiated_bt,
                metrics: PipelineMetrics {
                    vad_ms: defaults::VAD_OVERHEAD_MS,
                    stt_ms: 0,
                    eou_ms: defaults::EOU_IMPLICIT_MS,
                    translation_ms: 0,
                    tts_first_chunk_ms: 0,
                    first_audio_ms: 0,
                    total_ms: defaults::VAD_OVERHEAD_MS + defaults::EOU_IMPLICIT_MS,
                    peak_ram_mb: self.cfg.model_variant.estimated_ram_mb(),
                    thermal_throttled: req.thermal >= ThermalStatus::Serious,
                },
                bailed_backchannel: true,
            });
        }

        let _ = self.state.resp_promote_or_create(resp_id, item_id);
        let played = self
            .state
            .resp_advance_streaming()
            .map_err(|_| PipelineError::BargeInInterrupted)?;
        self.active_played_ms = Some(played.clone());

        self.decoder.reset();
        self.rvq_ring.flush_immediate();
        self.chunker = ClauseChunker::new(defaults::MIN_CLAUSE_WORDS);
        let effective_delay = self.decoder.update_thermal(req.thermal);
        self.last_effective_delay_frames = effective_delay;

        let encoded_frames = self.codec.encode_stream(&req.audio);
        let source_transcript = hint
            .map(|h| h.to_string())
            .unwrap_or_else(|| format!("speech_turn_{}", self.turn_counter));
        let (translated_text, monologue_tokens) = self.build_inner_monologue_tokens(
            &source_transcript,
            req.source_lang.as_str(),
            req.target_lang.as_str(),
        );

        let mut token_cursor = 0usize;
        let mut emitted_clauses = Vec::new();
        let mut decoded_samples = Vec::new();
        let prosody_w = self.decoder.prosody_preservation_weight();

        for frame in &encoded_frames {
            let next_tok = if self.decoder.scheduler().should_emit_target(frame.frame_idx)
                && token_cursor < monologue_tokens.len()
            {
                let t = monologue_tokens[token_cursor].clone();
                token_cursor += 1;
                Some(t)
            } else {
                None
            };
            let ms_frame = self.decoder.step(frame, next_tok);
            if let Some(tok) = &ms_frame.text_token {
                let mut delta = tok.clone();
                delta.push(' ');
                emitted_clauses.extend(self.chunker.feed(&delta));
            }
            if self.decoder.scheduler().should_emit_target(ms_frame.frame_idx) {
                self.rvq_ring
                    .push(ms_frame.frame_idx, ms_frame.tgt_rvq_tokens, frame.pitch_hz);
                if let Some(entry) = self.rvq_ring.pop() {
                    let pcm = self
                        .codec
                        .decode_frame(&entry.tokens, prosody_w, entry.source_pitch_hz);
                    decoded_samples.extend_from_slice(&pcm);
                }
            }
        }

        if let Some(last_src) = encoded_frames.last() {
            let tail_count = effective_delay.max(monologue_tokens.len().saturating_sub(token_cursor));
            for _ in 0..tail_count {
                let next_tok = if token_cursor < monologue_tokens.len() {
                    let t = monologue_tokens[token_cursor].clone();
                    token_cursor += 1;
                    Some(t)
                } else {
                    None
                };
                let ms_frame = self.decoder.step_tail(last_src, next_tok);
                if let Some(tok) = &ms_frame.text_token {
                    let mut delta = tok.clone();
                    delta.push(' ');
                    emitted_clauses.extend(self.chunker.feed(&delta));
                }
                self.rvq_ring
                    .push(ms_frame.frame_idx, ms_frame.tgt_rvq_tokens, last_src.pitch_hz);
                if let Some(entry) = self.rvq_ring.pop() {
                    let pcm = self
                        .codec
                        .decode_frame(&entry.tokens, prosody_w, entry.source_pitch_hz);
                    decoded_samples.extend_from_slice(&pcm);
                }
            }
        }

        if let Some(rem) = self.chunker.take_flush() {
            emitted_clauses.push(rem);
        }

        let audio_24k = MonoF32At24k::new(decoded_samples);
        played.store(audio_24k.duration_ms().raw(), Ordering::Release);
        self.active_played_ms = None;
        let _ = self.state.resp_retire();

        let throttled = req.thermal >= ThermalStatus::Serious;
        let thermal_penalty = match req.thermal {
            ThermalStatus::Nominal | ThermalStatus::Fair => 0,
            ThermalStatus::Serious => defaults::THERMAL_SERIOUS_PENALTY_MS,
            ThermalStatus::Critical => defaults::THERMAL_CRITICAL_PENALTY_MS,
        };
        let delay_ms = self.decoder.scheduler().delay_ms(self.cfg.frame_rate_hz);
        let step_ms = self.cfg.model_variant.step_latency_ms();
        let first_audio_ms = (delay_ms as u32)
            .saturating_add(step_ms * 2)
            .saturating_add(thermal_penalty);
        let total_ms = first_audio_ms.saturating_add((encoded_frames.len() as u32) * step_ms);

        Ok(TurnOutput {
            stack: self.kind(),
            source_transcript,
            translated_text,
            emitted_clauses,
            audio_24k,
            eou_probability: defaults::EOU_CONFIDENT_PROBABILITY,
            committed_delay_ms: DurationMs(delay_ms),
            negotiated_bt,
            metrics: PipelineMetrics {
                vad_ms: defaults::VAD_OVERHEAD_MS,
                stt_ms: step_ms,
                eou_ms: defaults::EOU_IMPLICIT_MS,
                translation_ms: step_ms * 2 + thermal_penalty,
                tts_first_chunk_ms: step_ms,
                first_audio_ms,
                total_ms,
                peak_ram_mb: self.cfg.model_variant.estimated_ram_mb(),
                thermal_throttled: throttled,
            },
            bailed_backchannel: false,
        })
    }

    fn interrupt_barge_in(&mut self) -> u64 {
        self.last_flushed_frames = self.rvq_ring.flush_immediate();
        self.decoder.reset();
        self.codec.reset();
        self.active_played_ms = None;
        self.stream_frame_idx = 0;

        let next_item = ItemId::new(format!("hibiki_barge_{}", self.turn_counter + 1));
        self.state
            .on_vad_speech_started(next_item, Millis::zero())
            .ok()
            .flatten()
            .map(|(_, played)| played)
            .unwrap_or(0)
    }

    fn reset(&mut self) {
        self.rvq_ring.flush_immediate();
        self.decoder.reset();
        self.codec.reset();
        self.chunker = ClauseChunker::new(defaults::MIN_CLAUSE_WORDS);
        self.active_played_ms = None;
        self.stream_frame_idx = 0;
        self.last_flushed_frames = 0;
        self.last_effective_delay_frames = self.cfg.delay_frames;
        let _ = self.state.resp_retire();
    }
}
