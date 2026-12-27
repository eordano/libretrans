use std::sync::atomic::Ordering;

use libretrans_core::audio::{peak_amplitude, rms_energy, BluetoothAudioProfile};
use libretrans_core::chunker::{ClauseChunker, PrefixStabilizer};
use libretrans_core::defaults as core_defaults;
use libretrans_core::eou::{combine_fusion, sigmoid_lerp, EouConfig, EouKind};
use libretrans_core::pipeline::{
    AcceleratorTarget, PipelineError, PipelineMetrics, QuantizationProfile, StackCapabilities,
    StackKind, StackStageSummary, ThermalStatus, TranslationRequest, TranslationStack, TurnOutput,
};
use libretrans_core::runtime::{
    dispatch_real_turn, real_inference_enabled, RealWorkerClient,
};
use libretrans_core::state::SessionState;
use libretrans_core::types::{DurationMs, ItemId, LangCode, Millis, MonoF32At24k, ResponseId};

use crate::arena::{ArenaAllocation, PlannedArena, ProgramDescriptor};
use crate::defaults;
use crate::isa::{ArmIsaLevel, KleidiMicrokernel, ThermalDispatchPlan};
use crate::vits_aligned::{SynthesizedOutput, VitsAlignedSynthesizer, WordAudioSpan};

pub const STACK_ID: &str = "alt-sme2-executorch";
pub const OPT_IN_ENV: &str = core_defaults::env::ENABLE_ALT_SME2_EXECUTORCH;

pub fn is_enabled_in_env() -> bool {
    let flag = std::env::var(OPT_IN_ENV).ok();
    let stack = std::env::var(core_defaults::env::LIBRETRANS_STACK).ok();
    is_enabled_from_env_values(flag.as_deref(), stack.as_deref())
}

fn is_enabled_from_env_values(flag: Option<&str>, stack_var: Option<&str>) -> bool {
    let flag_on = flag
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
        .unwrap_or(false);
    let stack_selected = stack_var
        .and_then(StackKind::parse)
        .map(|k| k == StackKind::AltSme2ExecuTorch)
        .unwrap_or(false);
    flag_on || stack_selected
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sme2ExecuTorchConfig {
    pub enabled: bool,
    pub isa_override: Option<ArmIsaLevel>,
    pub arena_bytes: usize,
    pub pte_program_dir: String,
    pub enable_qnn_delegation: bool,
}

impl Default for Sme2ExecuTorchConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            isa_override: None,
            arena_bytes: defaults::arena::DEFAULT_ARENA_BYTES,
            pte_program_dir: defaults::program::DEFAULT_PTE_DIR.to_string(),
            enable_qnn_delegation: false,
        }
    }
}

impl Sme2ExecuTorchConfig {
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        cfg.enabled = is_enabled_in_env();
        if let Ok(raw_isa) = std::env::var(defaults::env::ISA_OVERRIDE) {
            cfg.isa_override = ArmIsaLevel::parse(&raw_isa);
        }
        if let Ok(raw_bytes) = std::env::var(defaults::env::ARENA_BYTES) {
            if let Ok(parsed) = raw_bytes.trim().parse::<usize>() {
                cfg.arena_bytes = parsed;
            }
        }
        if let Ok(dir) = std::env::var(defaults::env::PTE_PROGRAM_DIR) {
            if !dir.trim().is_empty() {
                cfg.pte_program_dir = dir;
            }
        }
        cfg.enable_qnn_delegation =
            core_defaults::env_flag_enabled(defaults::env::ENABLE_QNN_DELEGATION);
        cfg
    }
}

struct ZeroCopyRingVad {
    ring: Vec<f32>,
    write_pos: usize,
    filled: usize,
    smoothed_prob: f32,
    threshold: f32,
    neg_threshold: f32,
}

impl ZeroCopyRingVad {
    fn new() -> Self {
        let threshold = core_defaults::turn_detection::THRESHOLD;
        let neg_threshold = (threshold - core_defaults::vad::NEG_THRESHOLD_DELTA)
            .max(core_defaults::vad::NEG_THRESHOLD_FLOOR);
        Self {
            ring: vec![0.0; defaults::vad::RING_CAPACITY_SAMPLES],
            write_pos: 0,
            filled: 0,
            smoothed_prob: 0.0,
            threshold,
            neg_threshold,
        }
    }

    fn ingest(&mut self, samples: &[f32]) {
        let cap = self.ring.len();
        if cap == 0 || samples.is_empty() {
            return;
        }
        if samples.len() >= cap {
            let tail = &samples[samples.len() - cap..];
            self.ring.copy_from_slice(tail);
            self.write_pos = 0;
            self.filled = cap;
            return;
        }
        let first_len = (cap - self.write_pos).min(samples.len());
        self.ring[self.write_pos..self.write_pos + first_len].copy_from_slice(&samples[..first_len]);
        let rem = samples.len() - first_len;
        if rem > 0 {
            self.ring[..rem].copy_from_slice(&samples[first_len..]);
        }
        self.write_pos = (self.write_pos + samples.len()) % cap;
        self.filled = (self.filled + samples.len()).min(cap);
    }

    fn detect_active_range(&mut self, samples: &[f32]) -> (usize, usize) {
        self.ingest(samples);
        self.smoothed_prob = 0.0;
        let win = core_defaults::vad::WINDOW_SAMPLES;
        let mut speech_start: Option<usize> = None;
        let mut speech_end: usize = 0;
        let mut active = false;

        for (i, chunk) in samples.chunks(win).enumerate() {
            let pos = i * win;
            let energy = rms_energy(chunk);
            let inst = if energy < defaults::vad::SILENCE_FLOOR_RMS {
                0.0
            } else {
                (energy * defaults::vad::ENERGY_GAIN).min(1.0)
            };
            self.smoothed_prob = (defaults::vad::SMOOTHING_ALPHA * inst
                + (1.0 - defaults::vad::SMOOTHING_ALPHA) * self.smoothed_prob)
                .clamp(0.0, 1.0);
            if !active && self.smoothed_prob >= self.threshold {
                active = true;
                if speech_start.is_none() {
                    speech_start = Some(pos);
                }
                speech_end = (pos + chunk.len()).min(samples.len());
            } else if active {
                if self.smoothed_prob >= self.neg_threshold {
                    speech_end = (pos + chunk.len()).min(samples.len());
                } else {
                    active = false;
                }
            }
        }

        match speech_start {
            Some(start) if speech_end > start => (start, speech_end),
            _ => (0, samples.len()),
        }
    }

    fn reset(&mut self) {
        self.write_pos = 0;
        self.filled = 0;
        self.smoothed_prob = 0.0;
    }
}

pub struct Sme2ExecuTorchStack {
    cfg: Sme2ExecuTorchConfig,
    active_isa: ArmIsaLevel,
    last_dispatch: ThermalDispatchPlan,
    programs: Vec<ProgramDescriptor>,
    arena: PlannedArena,
    vad: ZeroCopyRingVad,
    eou: EouConfig,
    tts: VitsAlignedSynthesizer,
    state: SessionState,
    turn_counter: u64,
    last_word_spans: Vec<WordAudioSpan>,
    last_audio_24k: MonoF32At24k,
    worker: Option<RealWorkerClient>,
}

impl Sme2ExecuTorchStack {
    pub fn new(cfg: Sme2ExecuTorchConfig) -> Result<Self, PipelineError> {
        if !cfg.enabled {
            return Err(PipelineError::Disabled {
                stack: STACK_ID,
                env_var: OPT_IN_ENV,
            });
        }
        let programs = ProgramDescriptor::default_bundle(&cfg.pte_program_dir);
        let arena = PlannedArena::new(cfg.arena_bytes)
            .map_err(|e| PipelineError::InvalidConfig(e.to_string()))?;
        arena
            .verify_budget(&programs)
            .map_err(|e| PipelineError::InvalidConfig(e.to_string()))?;

        let active_isa = ArmIsaLevel::resolve(cfg.isa_override);
        let last_dispatch = ThermalDispatchPlan::plan(active_isa, ThermalStatus::Nominal);
        let mut state = SessionState::new();
        let _ = state.activate(Millis::zero());

        let worker = if real_inference_enabled() {
            Some(RealWorkerClient::new(StackKind::AltSme2ExecuTorch))
        } else {
            None
        };

        Ok(Self {
            cfg,
            active_isa,
            last_dispatch,
            programs,
            arena,
            vad: ZeroCopyRingVad::new(),
            eou: EouConfig::default(),
            tts: VitsAlignedSynthesizer::new(),
            state,
            turn_counter: 0,
            last_word_spans: Vec::new(),
            last_audio_24k: MonoF32At24k::default(),
            worker,
        })
    }

    pub fn from_env() -> Result<Self, PipelineError> {
        Self::new(Sme2ExecuTorchConfig::from_env())
    }

    pub fn capabilities_descriptor() -> StackCapabilities {
        StackCapabilities {
            kind: StackKind::AltSme2ExecuTorch,
            enabled_by_default: false,
            accelerator: AcceleratorTarget::Armv9Sme2,
            quantization: QuantizationProfile::MixedInt4Int8,
            streaming_stt: true,
            unified_speech_to_speech: false,
            supports_voice_cloning: false,
            supports_barge_in: true,
            preferred_bluetooth: BluetoothAudioProfile::AsymmetricPhoneMicA2dpOut,
            estimated_ram_mb: defaults::capabilities::ESTIMATED_RAM_MB,
            estimated_first_audio_ms: defaults::capabilities::ESTIMATED_FIRST_AUDIO_MS,
            estimated_power_watts: defaults::capabilities::ESTIMATED_POWER_WATTS,
            stages: StackStageSummary {
                vad: defaults::capabilities::STAGE_VAD,
                stt: defaults::capabilities::STAGE_STT,
                turn_taking: defaults::capabilities::STAGE_TURN_TAKING,
                translation: defaults::capabilities::STAGE_TRANSLATION,
                tts: defaults::capabilities::STAGE_TTS,
            },
        }
    }

    pub fn last_word_spans(&self) -> &[WordAudioSpan] {
        &self.last_word_spans
    }

    pub fn config(&self) -> &Sme2ExecuTorchConfig {
        &self.cfg
    }

    pub fn active_isa(&self) -> ArmIsaLevel {
        self.active_isa
    }

    pub fn last_dispatch(&self) -> ThermalDispatchPlan {
        self.last_dispatch
    }

    pub fn arena(&self) -> &PlannedArena {
        &self.arena
    }

    pub fn programs(&self) -> &[ProgramDescriptor] {
        &self.programs
    }

    pub fn interrupt_barge_in_at(&mut self, played_ms: u64) -> SynthesizedOutput {
        self.tts.cancel();
        let next_item = ItemId::new(format!("item_barge_{}", self.turn_counter + 1));
        let _ = self.state.on_vad_speech_started(next_item, Millis::zero());
        let cut = VitsAlignedSynthesizer::truncate_at_barge_in(
            &self.last_audio_24k,
            &self.last_word_spans,
            played_ms,
        );
        self.last_audio_24k = cut.audio_24k.clone();
        self.last_word_spans = cut.word_spans.clone();
        cut
    }

    fn run_streaming_encoder(
        arena: &mut PlannedArena,
        enc_alloc: ArenaAllocation,
        kernel: KleidiMicrokernel,
        audio_slice: &[f32],
        source_lang: &LangCode,
        transcript_hint: Option<&str>,
    ) -> String {
        let scratch = arena.slice_mut(enc_alloc);
        let proj_len = defaults::stt::FEATURE_PROJECTION_LEN.min(scratch.len() / 2);
        for i in 0..proj_len {
            let sample = audio_slice.get(i * 4).copied().unwrap_or(0.0);
            scratch[i] = ((sample * 127.0).clamp(-127.0, 127.0) as i8) as u8;
            scratch[proj_len + i] = ((i as i8).wrapping_mul(3).wrapping_sub(64)) as u8;
        }
        let mut lhs = [0i8; defaults::stt::FEATURE_PROJECTION_LEN];
        let mut rhs = [0i8; defaults::stt::FEATURE_PROJECTION_LEN];
        for i in 0..proj_len {
            lhs[i] = scratch[i] as i8;
            rhs[i] = scratch[proj_len + i] as i8;
        }
        let _energy_proj = kernel.execute_dot_qc8w(&lhs[..proj_len], &rhs[..proj_len], defaults::stt::QUANT_SCALE);

        let mut stabilizer = PrefixStabilizer::new();
        let mut committed = Vec::new();
        if let Some(hint) = transcript_hint {
            let words: Vec<&str> = hint.split_whitespace().collect();
            let mut acc = String::new();
            for (idx, w) in words.iter().enumerate() {
                if idx > 0 {
                    acc.push(' ');
                }
                acc.push_str(w);
                committed.extend(stabilizer.update(&acc));
            }
            committed.extend(stabilizer.flush());
            return committed.join(" ");
        }

        if peak_amplitude(audio_slice) < core_defaults::stt::SILENCE_PEAK_THRESHOLD {
            return String::new();
        }
        let chunk_count = audio_slice.len().div_ceil(defaults::stt::STREAM_CHUNK_SAMPLES);
        format!("speech {} chunks ({})", chunk_count, source_lang.as_str())
    }

    fn run_planned_decoder(
        arena: &mut PlannedArena,
        dec_alloc: ArenaAllocation,
        kv_alloc: ArenaAllocation,
        kernel: KleidiMicrokernel,
        source_text: &str,
        source_lang: &LangCode,
        target_lang: &LangCode,
    ) -> (String, Vec<String>) {
        let mut lhs = [0i8; defaults::stt::FEATURE_PROJECTION_LEN];
        let mut packed = [0u8; defaults::stt::FEATURE_PROJECTION_LEN / 2];
        {
            let dec_buf = arena.slice_mut(dec_alloc);
            for (i, b) in source_text.bytes().take(defaults::stt::FEATURE_PROJECTION_LEN).enumerate() {
                dec_buf[i] = b;
                lhs[i] = (b as i8).wrapping_sub(64);
            }
        }
        {
            let kv_buf = arena.slice_mut(kv_alloc);
            for i in 0..packed.len() {
                let v = ((i as u8).wrapping_mul(17)).wrapping_add(5);
                kv_buf[i] = v;
                packed[i] = v;
            }
        }
        let _logit_proj = kernel.execute_int4_packed_dot(&lhs, &packed, defaults::stt::QUANT_SCALE);

        let translated = if source_lang == target_lang {
            source_text.to_string()
        } else {
            format!(
                "[{}:{}] {}",
                source_lang.as_str(),
                target_lang.as_str(),
                source_text
            )
        };
        let mut chunker = ClauseChunker::default_mobile();
        let mut clauses = Vec::new();
        for token in translated.split_inclusive(' ') {
            clauses.extend(chunker.feed(token));
        }
        if let Some(tail) = chunker.take_flush() {
            clauses.push(tail);
        }
        (translated, clauses)
    }

    fn evaluate_eou(&self, transcript: &str, speech_slice: &[f32]) -> (f32, DurationMs, bool) {
        let audio_ms = (speech_slice.len() as u64) * 1000 / core_defaults::vad::SAMPLE_RATE as u64;
        let suppress_backchannel = audio_ms < self.eou.min_speech_for_response_ms;

        let p_text = score_text_eou(transcript);
        let p_audio = score_audio_eou(speech_slice);
        let probability = match self.eou.kind {
            EouKind::Vad => 1.0,
            EouKind::Text | EouKind::Heuristic => p_text,
            EouKind::Audio => p_audio,
            EouKind::Fusion | EouKind::Integrated => combine_fusion(
                self.eou.fusion_rule,
                p_text,
                p_audio,
                self.eou.fusion_weight_text,
                transcript,
                audio_ms as u32,
            ),
        };
        let raw_delay = sigmoid_lerp(
            probability,
            self.eou.p_threshold,
            1.0,
            self.eou.max_delay_ms as u64,
            self.eou.min_delay_ms as u64,
        );
        let delay = raw_delay.min(self.eou.silence_hard_cap_ms as u64);
        (probability, DurationMs(delay), suppress_backchannel)
    }

    fn compute_stage_ms(&self, sme2_baseline_ms: u32, dispatch: ThermalDispatchPlan) -> u32 {
        let isa_scaled = self.active_isa.scale_latency_ms(sme2_baseline_ms);
        let delegated = if self.cfg.enable_qnn_delegation && self.active_isa < ArmIsaLevel::Sme2 {
            isa_scaled.saturating_sub(
                isa_scaled.saturating_mul(defaults::latency::QNN_DELEGATION_SPEEDUP_PCT) / 100,
            )
        } else {
            isa_scaled
        };
        dispatch.apply_latency_penalty(delegated)
    }
}

impl TranslationStack for Sme2ExecuTorchStack {
    fn kind(&self) -> StackKind {
        StackKind::AltSme2ExecuTorch
    }

    fn capabilities(&self) -> StackCapabilities {
        Self::capabilities_descriptor()
    }

    fn is_enabled(&self) -> bool {
        self.cfg.enabled
    }

    fn translate_turn(&mut self, req: &TranslationRequest) -> Result<TurnOutput, PipelineError> {
        if let Some(worker) = self.worker.as_mut() {
            let pte_dir = self.cfg.pte_program_dir.clone();
            let extra = [("pte_dir", pte_dir.as_str())];
            return dispatch_real_turn(
                worker,
                StackKind::AltSme2ExecuTorch,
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
        let item_id = ItemId::new(format!("item_{}", self.turn_counter));
        let resp_id = ResponseId::new(format!("resp_{}", self.turn_counter));

        let dispatch = ThermalDispatchPlan::plan(self.active_isa, req.thermal);
        self.last_dispatch = dispatch;

        let (start_idx, end_idx) = self.vad.detect_active_range(req.audio.samples());
        let speech_slice = &req.audio.samples()[start_idx..end_idx];

        let _ = self
            .state
            .on_vad_speech_started(item_id.clone(), Millis::zero());
        let _ = self
            .state
            .on_vad_speech_stopped(item_id.clone(), Millis(dur_ms));

        self.arena.reset();
        let enc_alloc = self
            .arena
            .plan_program(&self.programs[0])
            .map_err(|e| PipelineError::RuntimeUnavailable(e.to_string()))?;
        let dec_alloc = self
            .arena
            .plan_program(&self.programs[1])
            .map_err(|e| PipelineError::RuntimeUnavailable(e.to_string()))?;
        let voc_alloc = self
            .arena
            .plan_program(&self.programs[2])
            .map_err(|e| PipelineError::RuntimeUnavailable(e.to_string()))?;
        let kv_alloc = self
            .arena
            .plan_program(&self.programs[3])
            .map_err(|e| PipelineError::RuntimeUnavailable(e.to_string()))?;

        let enc_kernel = self.active_isa.select_encoder_kernel();
        let dec_kernel = self.active_isa.select_decoder_kernel();

        let source_transcript = Self::run_streaming_encoder(
            &mut self.arena,
            enc_alloc,
            enc_kernel,
            speech_slice,
            &req.source_lang,
            req.transcript_hint.as_deref(),
        );

        let (eou_probability, committed_delay_ms, suppress_backchannel) =
            self.evaluate_eou(&source_transcript, speech_slice);
        let negotiated_bt = req
            .bt_policy
            .negotiate(req.peer_supports_le_audio, req.has_nearby_peer);

        let vad_ms = defaults::latency::VAD_BASE_MS;
        let stt_ms = self.compute_stage_ms(defaults::latency::STT_SME2_MS, dispatch);
        let eou_ms = defaults::latency::EOU_BASE_MS;

        if suppress_backchannel || source_transcript.is_empty() {
            self.last_word_spans.clear();
            self.last_audio_24k = MonoF32At24k::default();
            let _ = self.state.resp_retire();
            return Ok(TurnOutput {
                stack: self.kind(),
                source_transcript,
                translated_text: String::new(),
                emitted_clauses: Vec::new(),
                audio_24k: MonoF32At24k::default(),
                eou_probability,
                committed_delay_ms,
                negotiated_bt,
                metrics: PipelineMetrics {
                    vad_ms,
                    stt_ms,
                    eou_ms,
                    translation_ms: 0,
                    tts_first_chunk_ms: 0,
                    first_audio_ms: 0,
                    total_ms: vad_ms + stt_ms + eou_ms,
                    peak_ram_mb: defaults::capabilities::ESTIMATED_RAM_MB,
                    thermal_throttled: dispatch.throttled,
                },
                bailed_backchannel: true,
            });
        }

        let _ = self.state.resp_promote_or_create(resp_id, item_id);
        let played = self
            .state
            .resp_advance_streaming()
            .map_err(|_| PipelineError::BargeInInterrupted)?;

        let (translated_text, emitted_clauses) = Self::run_planned_decoder(
            &mut self.arena,
            dec_alloc,
            kv_alloc,
            dec_kernel,
            &source_transcript,
            &req.source_lang,
            &req.target_lang,
        );

        let voc_scratch = self.arena.slice_mut(voc_alloc);
        let magic = self.programs[2].pte_header_signature();
        if voc_scratch.len() >= magic.len() {
            voc_scratch[..magic.len()].copy_from_slice(&magic);
        }

        let synth = self
            .tts
            .synthesize_sentences(&emitted_clauses, req.voice.as_deref());
        played.store(synth.audio_24k.duration_ms().raw(), Ordering::Release);
        self.last_word_spans = synth.word_spans;
        self.last_audio_24k = synth.audio_24k.clone();
        let _ = self.state.resp_retire();

        let translation_ms = self.compute_stage_ms(defaults::latency::TRANSLATION_SME2_MS, dispatch);
        let tts_first_chunk_ms =
            self.compute_stage_ms(defaults::latency::TTS_FIRST_CHUNK_SME2_MS, dispatch);
        let tts_tail_ms = self.compute_stage_ms(defaults::latency::TTS_TAIL_SME2_MS, dispatch);
        let first_audio_ms = vad_ms + stt_ms + eou_ms + translation_ms + tts_first_chunk_ms;
        let total_ms = first_audio_ms + tts_tail_ms;

        Ok(TurnOutput {
            stack: self.kind(),
            source_transcript,
            translated_text,
            emitted_clauses,
            audio_24k: synth.audio_24k,
            eou_probability,
            committed_delay_ms,
            negotiated_bt,
            metrics: PipelineMetrics {
                vad_ms,
                stt_ms,
                eou_ms,
                translation_ms,
                tts_first_chunk_ms,
                first_audio_ms,
                total_ms,
                peak_ram_mb: defaults::capabilities::ESTIMATED_RAM_MB,
                thermal_throttled: dispatch.throttled,
            },
            bailed_backchannel: false,
        })
    }

    fn interrupt_barge_in(&mut self) -> u64 {
        self.tts.cancel();
        let next_item = ItemId::new(format!("item_barge_{}", self.turn_counter + 1));
        let played = self
            .state
            .on_vad_speech_started(next_item, Millis::zero())
            .ok()
            .flatten()
            .map(|(_, played_ms)| played_ms)
            .unwrap_or(0);
        let cut = VitsAlignedSynthesizer::truncate_at_barge_in(
            &self.last_audio_24k,
            &self.last_word_spans,
            played,
        );
        self.last_audio_24k = cut.audio_24k;
        self.last_word_spans = cut.word_spans;
        played
    }

    fn reset(&mut self) {
        self.vad.reset();
        self.arena.reset();
        self.tts.reset();
        self.last_word_spans.clear();
        self.last_audio_24k = MonoF32At24k::default();
        let _ = self.state.resp_retire();
    }
}

fn score_text_eou(transcript: &str) -> f32 {
    let trimmed = transcript.trim();
    if trimmed.is_empty() {
        return defaults::eou::TEXT_EMPTY_P;
    }
    match trimmed.chars().last() {
        Some('.' | '!' | '?' | '。' | '！' | '？') => defaults::eou::TEXT_STRONG_TERMINATOR_P,
        Some(',' | ';' | ':' | '，' | '；') => defaults::eou::TEXT_SOFT_TERMINATOR_P,
        _ => {
            let last = trimmed
                .split_whitespace()
                .last()
                .unwrap_or("")
                .to_ascii_lowercase();
            match last.as_str() {
                "um" | "uh" | "er" => defaults::eou::TEXT_FILLER_P,
                "and" | "but" | "or" | "so" | "the" | "to" | "because" => {
                    defaults::eou::TEXT_CONTINUATION_P
                }
                _ => defaults::eou::TEXT_NEUTRAL_P,
            }
        }
    }
}

fn score_audio_eou(audio_16k: &[f32]) -> f32 {
    if audio_16k.len() < defaults::eou::AUDIO_MIN_SAMPLES {
        return defaults::eou::TEXT_EMPTY_P;
    }
    let tail_len = (audio_16k.len() / defaults::eou::AUDIO_TAIL_FRACTION_DIV)
        .max(defaults::eou::AUDIO_TAIL_MIN_SAMPLES)
        .min(audio_16k.len());
    let body_rms = rms_energy(&audio_16k[..audio_16k.len() - tail_len]);
    let tail_rms = rms_energy(&audio_16k[audio_16k.len() - tail_len..]);
    if body_rms < defaults::eou::AUDIO_BODY_RMS_FLOOR {
        return defaults::eou::TEXT_EMPTY_P;
    }
    let ratio = (tail_rms / body_rms).clamp(0.0, 2.0);
    (1.0 - defaults::eou::AUDIO_DECAY_SLOPE * ratio)
        .clamp(defaults::eou::AUDIO_P_MIN, defaults::eou::AUDIO_P_MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use libretrans_core::audio::synth_speech_like_16k;

    fn enabled_cfg(isa: ArmIsaLevel) -> Sme2ExecuTorchConfig {
        Sme2ExecuTorchConfig {
            enabled: true,
            isa_override: Some(isa),
            ..Sme2ExecuTorchConfig::default()
        }
    }

    #[test]
    fn disabled_by_default_rejects_construction() {
        let cfg = Sme2ExecuTorchConfig::default();
        assert!(!cfg.enabled);
        let err = Sme2ExecuTorchStack::new(cfg).err().unwrap();
        assert_eq!(
            err,
            PipelineError::Disabled {
                stack: STACK_ID,
                env_var: OPT_IN_ENV,
            }
        );

        let caps = Sme2ExecuTorchStack::capabilities_descriptor();
        assert!(!caps.enabled_by_default);
        assert_eq!(caps.kind, StackKind::AltSme2ExecuTorch);
        assert_eq!(caps.accelerator, AcceleratorTarget::Armv9Sme2);
        assert_eq!(caps.quantization, QuantizationProfile::MixedInt4Int8);
        assert!(caps.streaming_stt);
        assert_eq!(caps.estimated_ram_mb, 1480);
        assert_eq!(caps.estimated_first_audio_ms, 740);
        assert!((caps.estimated_power_watts - 1.25).abs() < 1e-5);
    }

    #[test]
    fn env_opt_in_accepts_flag_or_stack_selector() {
        assert!(!is_enabled_from_env_values(None, None));
        assert!(!is_enabled_from_env_values(Some("0"), Some("default")));
        assert!(is_enabled_from_env_values(Some("1"), None));
        assert!(is_enabled_from_env_values(Some("true"), None));
        assert!(is_enabled_from_env_values(None, Some("alt-sme2-executorch")));
        assert!(is_enabled_from_env_values(None, Some("sme2")));
    }

    #[test]
    fn rejects_arena_smaller_than_program_budget() {
        let cfg = Sme2ExecuTorchConfig {
            enabled: true,
            arena_bytes: 1024,
            ..Sme2ExecuTorchConfig::default()
        };
        let err = Sme2ExecuTorchStack::new(cfg).err().unwrap();
        assert!(matches!(err, PipelineError::InvalidConfig(_)));
    }

    #[test]
    fn full_turn_translation_produces_word_spans_and_reuses_arena() {
        let mut stack = Sme2ExecuTorchStack::new(enabled_cfg(ArmIsaLevel::Sme2)).unwrap();
        assert!(stack.is_enabled());
        assert_eq!(stack.kind(), StackKind::AltSme2ExecuTorch);
        assert_eq!(stack.active_isa(), ArmIsaLevel::Sme2);
        let initial_ptr = stack.arena().buffer_ptr();

        let mut req = TranslationRequest::new("en", "es", synth_speech_like_16k(1400, 0.5));
        req.transcript_hint =
            Some("Good morning, let us begin the live translation session today.".to_string());
        let out = stack.translate_turn(&req).unwrap();

        assert!(!out.bailed_backchannel);
        assert_eq!(out.stack, StackKind::AltSme2ExecuTorch);
        assert!(out.translated_text.starts_with("[en:es] "));
        assert!(!out.emitted_clauses.is_empty());
        assert!(!out.audio_24k.is_empty());
        assert!(out.eou_probability > 0.5);
        assert_eq!(out.metrics.first_audio_ms, 740);
        assert!(!out.metrics.thermal_throttled);
        assert_eq!(stack.arena().buffer_ptr(), initial_ptr);

        let spans = stack.last_word_spans();
        assert!(!spans.is_empty());
        for pair in spans.windows(2) {
            assert!(pair[0].end_ms <= pair[1].start_ms);
            assert!(pair[0].end_sample <= pair[1].start_sample);
        }

        let mid_ms = spans[1].start_ms + 30;
        let cut = stack.interrupt_barge_in_at(mid_ms);
        assert_eq!(cut.audio_24k.duration_ms().raw(), mid_ms);
        assert_eq!(stack.last_word_spans().len(), cut.word_spans.len());
        assert!(stack.last_word_spans().last().unwrap().end_ms <= mid_ms);
    }

    #[test]
    fn backchannel_and_short_audio_are_handled() {
        let mut stack = Sme2ExecuTorchStack::new(enabled_cfg(ArmIsaLevel::Sme2)).unwrap();

        let short_req = TranslationRequest::new("en", "fr", synth_speech_like_16k(40, 0.5));
        assert!(matches!(
            stack.translate_turn(&short_req),
            Err(PipelineError::AudioTooShort { .. })
        ));

        let mut backchannel = TranslationRequest::new("en", "fr", synth_speech_like_16k(300, 0.4));
        backchannel.transcript_hint = Some("uh huh".to_string());
        let out = stack.translate_turn(&backchannel).unwrap();
        assert!(out.bailed_backchannel);
        assert!(out.audio_24k.is_empty());
        assert!(stack.last_word_spans().is_empty());
    }

    #[test]
    fn isa_tiers_and_thermal_throttling_scale_latency_and_tiles() {
        let mut sme2_stack = Sme2ExecuTorchStack::new(enabled_cfg(ArmIsaLevel::Sme2)).unwrap();
        let mut sve2_stack = Sme2ExecuTorchStack::new(enabled_cfg(ArmIsaLevel::Sve2)).unwrap();
        let mut neon_stack =
            Sme2ExecuTorchStack::new(enabled_cfg(ArmIsaLevel::NeonDotProd)).unwrap();
        let mut scalar_stack =
            Sme2ExecuTorchStack::new(enabled_cfg(ArmIsaLevel::PortableScalar)).unwrap();

        let mut req = TranslationRequest::new("en", "de", synth_speech_like_16k(1200, 0.5));
        req.transcript_hint = Some("Testing ISA dispatch tiers cleanly.".to_string());

        let out_sme2 = sme2_stack.translate_turn(&req).unwrap();
        let out_sve2 = sve2_stack.translate_turn(&req).unwrap();
        let out_neon = neon_stack.translate_turn(&req).unwrap();
        let out_scalar = scalar_stack.translate_turn(&req).unwrap();

        assert!(out_sme2.metrics.first_audio_ms < out_sve2.metrics.first_audio_ms);
        assert!(out_sve2.metrics.first_audio_ms < out_neon.metrics.first_audio_ms);
        assert!(out_neon.metrics.first_audio_ms < out_scalar.metrics.first_audio_ms);

        req.thermal = ThermalStatus::Serious;
        let out_serious = sme2_stack.translate_turn(&req).unwrap();
        assert!(out_serious.metrics.thermal_throttled);
        assert!(out_serious.metrics.first_audio_ms > out_sme2.metrics.first_audio_ms);
        assert_eq!(sme2_stack.last_dispatch().threads, defaults::isa::SERIOUS_THREADS);
        assert_eq!(
            sme2_stack.last_dispatch().tile_bytes,
            defaults::isa::SME2_TILE_WIDTH_BYTES / defaults::isa::SERIOUS_TILE_DIVISOR
        );

        req.thermal = ThermalStatus::Critical;
        let out_critical = sme2_stack.translate_turn(&req).unwrap();
        assert!(out_critical.metrics.thermal_throttled);
        assert!(out_critical.metrics.first_audio_ms > out_serious.metrics.first_audio_ms);
        assert_eq!(sme2_stack.last_dispatch().threads, defaults::isa::CRITICAL_THREADS);
    }

    #[test]
    fn trait_barge_in_and_reset_clear_word_spans() {
        let mut stack = Sme2ExecuTorchStack::new(enabled_cfg(ArmIsaLevel::Sme2)).unwrap();
        let mut req = TranslationRequest::new("en", "es", synth_speech_like_16k(1200, 0.5));
        req.transcript_hint = Some("Hello there friend.".to_string());
        let _ = stack.translate_turn(&req).unwrap();
        assert!(!stack.last_word_spans().is_empty());

        let played = stack.interrupt_barge_in();
        assert_eq!(played, 0);
        assert!(stack.last_word_spans().is_empty());

        let _ = stack.translate_turn(&req).unwrap();
        assert!(!stack.last_word_spans().is_empty());
        stack.reset();
        assert!(stack.last_word_spans().is_empty());
        assert_eq!(stack.arena().used(), 0);
    }
}
