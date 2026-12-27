use std::sync::atomic::Ordering;

use libretrans_core::audio::{rms_energy, BluetoothAudioProfile, BluetoothRoutingPolicy};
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
use libretrans_core::types::{DurationMs, ItemId, Millis, MonoF32At16k, MonoF32At24k, ResponseId};

use crate::defaults::{
    self, bluetooth as bt_defaults, capabilities as cap_defaults, env as alt_env,
    eou as eou_defaults, litert as litert_defaults, metrics as metric_defaults,
    voice_clone as vc_defaults, OPT_IN_ENV, STACK_ID,
};
use crate::litert::{AotCompiledModel, DimensityTier, LiteRtBackend};
use crate::sensevoice::{SenseVoiceAsr, SenseVoiceBackendKind};
use crate::translategemma::TranslateGemmaEngine;
use crate::voice_clone::{VoiceCloneTts, VoiceTimbreProfile};

pub fn is_enabled_in_env() -> bool {
    if core_defaults::env_flag_enabled(OPT_IN_ENV) {
        return true;
    }
    std::env::var(core_defaults::env::LIBRETRANS_STACK)
        .ok()
        .and_then(|v| StackKind::parse(&v))
        == Some(StackKind::AltLiteRtGemma)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiteRtGemmaConfig {
    pub enabled: bool,
    pub accelerator_backend: LiteRtBackend,
    pub dimensity_tier: DimensityTier,
    pub aot_cache_dir: String,
    pub voice_clone_enabled: bool,
}

impl Default for LiteRtGemmaConfig {
    fn default() -> Self {
        Self {
            enabled: cap_defaults::ENABLED_BY_DEFAULT,
            accelerator_backend: LiteRtBackend::MediaTekNeuroPilot,
            dimensity_tier: DimensityTier::Dimensity9400,
            aot_cache_dir: litert_defaults::DEFAULT_AOT_CACHE_DIR.to_string(),
            voice_clone_enabled: vc_defaults::DEFAULT_VOICE_CLONE_ENABLED,
        }
    }
}

impl LiteRtGemmaConfig {
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        cfg.enabled = is_enabled_in_env();
        if let Ok(raw_backend) = std::env::var(alt_env::LITERT_BACKEND) {
            if let Ok(parsed) = LiteRtBackend::parse(&raw_backend) {
                cfg.accelerator_backend = parsed;
            }
        }
        if let Ok(raw_tier) = std::env::var(alt_env::DIMENSITY_TIER) {
            if let Some(tier) = DimensityTier::parse(&raw_tier) {
                cfg.dimensity_tier = tier;
            }
        }
        if let Ok(dir) = std::env::var(alt_env::AOT_CACHE_DIR) {
            if !dir.trim().is_empty() {
                cfg.aot_cache_dir = dir;
            }
        }
        if let Ok(vc) = std::env::var(alt_env::VOICE_CLONE) {
            cfg.voice_clone_enabled = matches!(
                vc.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            );
        }
        cfg
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BluetoothRoutePlan {
    pub profile: BluetoothAudioProfile,
    pub capture_path: &'static str,
    pub playback_path: &'static str,
    pub codec: &'static str,
    pub aec_active: bool,
    pub ambient_ducking_db: f32,
    pub added_latency_ms: u32,
    pub wideband_preserved: bool,
}

#[derive(Default)]
pub struct BluetoothAudioController {
    last_plan: Option<BluetoothRoutePlan>,
    negotiation_count: u64,
}

impl BluetoothAudioController {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn negotiate_route(
        &mut self,
        policy: &BluetoothRoutingPolicy,
        peer_supports_le_audio: bool,
        has_nearby_peer: bool,
    ) -> BluetoothRoutePlan {
        let profile = policy.negotiate(peer_supports_le_audio, has_nearby_peer);
        let (capture_path, playback_path, codec, added_latency_ms) = match profile {
            BluetoothAudioProfile::AsymmetricPhoneMicA2dpOut => (
                bt_defaults::CAPTURE_PHONE_MIC,
                bt_defaults::PLAYBACK_A2DP,
                bt_defaults::CODEC_A2DP,
                bt_defaults::A2DP_ADDED_LATENCY_MS,
            ),
            BluetoothAudioProfile::LeAudioIsochronousLc3 => (
                bt_defaults::CAPTURE_LC3_CIS,
                bt_defaults::PLAYBACK_LC3_ISO,
                bt_defaults::CODEC_LC3_ISO,
                bt_defaults::LC3_ISO_ADDED_LATENCY_MS,
            ),
            BluetoothAudioProfile::DualPhoneBleRelay => (
                bt_defaults::CAPTURE_DUAL_PHONE_LOCAL,
                bt_defaults::PLAYBACK_BLE_RELAY,
                bt_defaults::CODEC_BLE_RELAY,
                bt_defaults::BLE_RELAY_ADDED_LATENCY_MS,
            ),
            BluetoothAudioProfile::ClassicHfpScoFallback => (
                bt_defaults::CAPTURE_SCO_HFP,
                bt_defaults::PLAYBACK_SCO,
                bt_defaults::CODEC_SCO,
                bt_defaults::SCO_ADDED_LATENCY_MS,
            ),
        };
        let plan = BluetoothRoutePlan {
            profile,
            capture_path,
            playback_path,
            codec,
            aec_active: policy.enable_aec,
            ambient_ducking_db: if policy.duck_ambient_on_tts {
                bt_defaults::DUCKING_ATTENUATION_DB
            } else {
                bt_defaults::NO_DUCKING_DB
            },
            added_latency_ms,
            wideband_preserved: profile.preserves_wideband_playback(),
        };
        self.negotiation_count += 1;
        self.last_plan = Some(plan.clone());
        plan
    }

    pub fn last_plan(&self) -> Option<&BluetoothRoutePlan> {
        self.last_plan.as_ref()
    }

    pub fn negotiation_count(&self) -> u64 {
        self.negotiation_count
    }

    pub fn reset(&mut self) {
        self.last_plan = None;
    }
}

pub struct LiteRtGemmaStack {
    cfg: LiteRtGemmaConfig,
    asr: SenseVoiceAsr,
    translator: TranslateGemmaEngine,
    tts: VoiceCloneTts,
    eou_cfg: EouConfig,
    bt_controller: BluetoothAudioController,
    state: SessionState,
    turn_counter: u64,
    last_timbre_applied: bool,
    worker: Option<RealWorkerClient>,
}

impl LiteRtGemmaStack {
    pub fn new(cfg: LiteRtGemmaConfig) -> Result<Self, PipelineError> {
        if !cfg.enabled {
            return Err(PipelineError::Disabled {
                stack: STACK_ID,
                env_var: OPT_IN_ENV,
            });
        }
        let asr = SenseVoiceAsr::new(
            SenseVoiceBackendKind::SenseVoiceSmall,
            cfg.accelerator_backend,
            cfg.dimensity_tier,
            &cfg.aot_cache_dir,
        )?;
        let translator = TranslateGemmaEngine::new(
            cfg.accelerator_backend,
            cfg.dimensity_tier,
            &cfg.aot_cache_dir,
        )?;
        let tts = VoiceCloneTts::new(cfg.voice_clone_enabled);
        let mut state = SessionState::new();
        let _ = state.activate(Millis::zero());

        let worker = if real_inference_enabled() {
            Some(RealWorkerClient::new(StackKind::AltLiteRtGemma))
        } else {
            None
        };

        Ok(Self {
            cfg,
            asr,
            translator,
            tts,
            eou_cfg: EouConfig::default(),
            bt_controller: BluetoothAudioController::new(),
            state,
            turn_counter: 0,
            last_timbre_applied: false,
            worker,
        })
    }

    pub fn from_env() -> Result<Self, PipelineError> {
        Self::new(LiteRtGemmaConfig::from_env())
    }

    pub fn capabilities_descriptor() -> StackCapabilities {
        StackCapabilities {
            kind: StackKind::AltLiteRtGemma,
            enabled_by_default: cap_defaults::ENABLED_BY_DEFAULT,
            accelerator: AcceleratorTarget::MediaTekNeuroPilot,
            quantization: QuantizationProfile::MixedInt4Int8,
            streaming_stt: cap_defaults::STREAMING_STT,
            unified_speech_to_speech: cap_defaults::UNIFIED_SPEECH_TO_SPEECH,
            supports_voice_cloning: cap_defaults::SUPPORTS_VOICE_CLONING,
            supports_barge_in: cap_defaults::SUPPORTS_BARGE_IN,
            preferred_bluetooth: BluetoothAudioProfile::LeAudioIsochronousLc3,
            estimated_ram_mb: cap_defaults::ESTIMATED_RAM_MB,
            estimated_first_audio_ms: cap_defaults::ESTIMATED_FIRST_AUDIO_MS,
            estimated_power_watts: cap_defaults::ESTIMATED_POWER_WATTS,
            stages: StackStageSummary {
                vad: cap_defaults::STAGE_VAD,
                stt: cap_defaults::STAGE_STT,
                turn_taking: cap_defaults::STAGE_TURN_TAKING,
                translation: cap_defaults::STAGE_TRANSLATION,
                tts: cap_defaults::STAGE_TTS,
            },
        }
    }

    pub fn config(&self) -> &LiteRtGemmaConfig {
        &self.cfg
    }

    pub fn asr_aot_model(&self) -> &AotCompiledModel {
        self.asr.compiled_model()
    }

    pub fn translator_aot_model(&self) -> &AotCompiledModel {
        self.translator.compiled_model()
    }

    pub fn last_bluetooth_route(&self) -> Option<&BluetoothRoutePlan> {
        self.bt_controller.last_plan()
    }

    pub fn last_timbre_applied(&self) -> bool {
        self.last_timbre_applied
    }

    pub fn session_state(&self) -> &SessionState {
        &self.state
    }

    pub fn enroll_voice_profile(
        &mut self,
        name: &str,
        reference_16k: &MonoF32At16k,
    ) -> Result<VoiceTimbreProfile, PipelineError> {
        let profile = self.tts.enroll(name, reference_16k)?;
        if let Some(worker) = self.worker.as_mut() {
            worker.enroll_voice(name, reference_16k)?;
        }
        Ok(profile)
    }

    fn evaluate_eou(&self, transcript: &str, audio_16k: &[f32]) -> (f32, DurationMs, bool) {
        let audio_ms = (audio_16k.len() as u64) * 1000 / MonoF32At16k::SAMPLE_RATE as u64;
        let suppress_backchannel = audio_ms < self.eou_cfg.min_speech_for_response_ms;

        let p_text = score_text_head(transcript);
        let p_audio = score_audio_head(audio_16k);
        let probability = match self.eou_cfg.kind {
            EouKind::Vad => 1.0,
            EouKind::Text | EouKind::Heuristic => p_text,
            EouKind::Audio => p_audio,
            EouKind::Fusion | EouKind::Integrated => combine_fusion(
                self.eou_cfg.fusion_rule,
                p_text,
                p_audio,
                self.eou_cfg.fusion_weight_text,
                transcript,
                audio_ms as u32,
            ),
        };
        let raw_delay = sigmoid_lerp(
            probability,
            self.eou_cfg.p_threshold,
            1.0,
            self.eou_cfg.max_delay_ms as u64,
            self.eou_cfg.min_delay_ms as u64,
        );
        let capped = raw_delay.min(self.eou_cfg.silence_hard_cap_ms as u64);
        (probability, DurationMs(capped), suppress_backchannel)
    }
}

impl TranslationStack for LiteRtGemmaStack {
    fn kind(&self) -> StackKind {
        StackKind::AltLiteRtGemma
    }

    fn capabilities(&self) -> StackCapabilities {
        let mut caps = Self::capabilities_descriptor();
        caps.accelerator = self.cfg.accelerator_backend.accelerator_target();
        caps.supports_voice_cloning = self.cfg.voice_clone_enabled;
        caps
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

        let dur_ms = req.audio.duration_ms().raw();
        if dur_ms < core_defaults::vad::MIN_SPEECH_MS {
            return Err(PipelineError::AudioTooShort {
                ms: dur_ms,
                min_ms: core_defaults::vad::MIN_SPEECH_MS,
            });
        }

        self.translator
            .validate_language_pair(&req.source_lang, &req.target_lang)?;

        if let Some(worker) = self.worker.as_mut() {
            let vc = if self.cfg.voice_clone_enabled { "1" } else { "0" };
            let extra = [("voice_clone", vc)];
            return dispatch_real_turn(
                worker,
                StackKind::AltLiteRtGemma,
                &mut self.state,
                &mut self.turn_counter,
                req,
                &extra,
            );
        }

        self.turn_counter += 1;
        let item_id = ItemId::new(format!("item_{}", self.turn_counter));
        let resp_id = ResponseId::new(format!("resp_{}", self.turn_counter));

        let bt_plan = self.bt_controller.negotiate_route(
            &req.bt_policy,
            req.peer_supports_le_audio,
            req.has_nearby_peer,
        );

        let _ = self
            .state
            .on_vad_speech_started(item_id.clone(), Millis::zero());

        let asr_res = self.asr.transcribe_chunked(
            &req.audio,
            &req.source_lang,
            req.transcript_hint.as_deref(),
            bt_plan.aec_active,
        );

        let speech_slice = if let Some(first) = asr_res.speech_segments.first() {
            let end = asr_res
                .speech_segments
                .last()
                .map(|s| s.end_sample)
                .unwrap_or(first.end_sample)
                .min(req.audio.len());
            &req.audio.samples()[first.start_sample..end]
        } else {
            req.audio.samples()
        };

        let _ = self
            .state
            .on_vad_speech_stopped(item_id.clone(), Millis(dur_ms));

        let (eou_prob, committed_delay, suppress_backchannel) =
            self.evaluate_eou(&asr_res.clean_text, speech_slice);

        let thermal_penalty = match req.thermal {
            ThermalStatus::Critical => metric_defaults::THERMAL_CRITICAL_PENALTY_MS,
            ThermalStatus::Serious => metric_defaults::THERMAL_SERIOUS_PENALTY_MS,
            ThermalStatus::Nominal | ThermalStatus::Fair => 0,
        };
        let tier_scale = self.cfg.dimensity_tier.latency_scale();
        let stt_ms = ((metric_defaults::BASE_STT_MS as f32) * tier_scale).round() as u32
            + thermal_penalty / 2;

        if suppress_backchannel || asr_res.clean_text.is_empty() {
            let _ = self.state.resp_retire();
            self.last_timbre_applied = false;
            return Ok(TurnOutput {
                stack: self.kind(),
                source_transcript: asr_res.clean_text,
                translated_text: String::new(),
                emitted_clauses: Vec::new(),
                audio_24k: MonoF32At24k::default(),
                eou_probability: eou_prob,
                committed_delay_ms: committed_delay,
                negotiated_bt: bt_plan.profile,
                metrics: PipelineMetrics {
                    vad_ms: metric_defaults::BASE_VAD_MS,
                    stt_ms,
                    eou_ms: metric_defaults::BASE_EOU_MS,
                    translation_ms: 0,
                    tts_first_chunk_ms: 0,
                    first_audio_ms: 0,
                    total_ms: metric_defaults::BASE_VAD_MS + stt_ms + metric_defaults::BASE_EOU_MS,
                    peak_ram_mb: defaults::capabilities::ESTIMATED_RAM_MB,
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

        let tg_out = self.translator.translate_streaming(
            &asr_res.clean_text,
            &req.source_lang,
            &req.target_lang,
            req.thermal,
        )?;

        self.tts.clear_cancel();
        let synth = self
            .tts
            .synthesize_clauses(&tg_out.emitted_clauses, req.voice.as_deref());
        self.last_timbre_applied = synth.timbre_applied;
        self.asr
            .update_echo_reference(rms_energy(synth.audio_24k.samples()));

        let audio_ms = synth.audio_24k.duration_ms().raw();
        played.store(audio_ms, Ordering::Release);

        let translation_ms = ((metric_defaults::BASE_TRANSLATION_MS as f32) * tier_scale).round()
            as u32
            + thermal_penalty;
        let tts_first_chunk_ms = metric_defaults::BASE_TTS_FIRST_CHUNK_MS
            + if synth.timbre_applied {
                metric_defaults::VOICE_CLONE_OVERHEAD_MS
            } else {
                0
            };
        let first_audio_ms = metric_defaults::BASE_VAD_MS
            + stt_ms
            + metric_defaults::BASE_EOU_MS
            + translation_ms
            + tts_first_chunk_ms
            + bt_plan.added_latency_ms;

        Ok(TurnOutput {
            stack: self.kind(),
            source_transcript: asr_res.clean_text,
            translated_text: tg_out.translated_text,
            emitted_clauses: tg_out.emitted_clauses,
            audio_24k: synth.audio_24k,
            eou_probability: eou_prob,
            committed_delay_ms: committed_delay,
            negotiated_bt: bt_plan.profile,
            metrics: PipelineMetrics {
                vad_ms: metric_defaults::BASE_VAD_MS,
                stt_ms,
                eou_ms: metric_defaults::BASE_EOU_MS,
                translation_ms,
                tts_first_chunk_ms,
                first_audio_ms,
                total_ms: first_audio_ms + (audio_ms as u32 / 4),
                peak_ram_mb: defaults::capabilities::ESTIMATED_RAM_MB,
                thermal_throttled: tg_out.thermal_throttled,
            },
            bailed_backchannel: false,
        })
    }

    fn interrupt_barge_in(&mut self) -> u64 {
        self.tts.cancel();
        let next_item = ItemId::new(format!("item_barge_{}", self.turn_counter + 1));
        self.state
            .on_vad_speech_started(next_item, Millis::zero())
            .ok()
            .flatten()
            .map(|(_, played)| played)
            .unwrap_or(0)
    }

    fn reset(&mut self) {
        self.asr.reset();
        self.translator.reset();
        self.tts.reset();
        self.bt_controller.reset();
        self.last_timbre_applied = false;
        let _ = self.state.resp_retire();
    }
}

fn score_text_head(transcript: &str) -> f32 {
    let trimmed = transcript.trim();
    if trimmed.is_empty() {
        return eou_defaults::DEFAULT_PROB;
    }
    match trimmed.chars().last() {
        Some('.' | '!' | '?' | '。' | '！' | '？') => eou_defaults::STRONG_TERM_PROB,
        Some(',' | ';' | ':' | '，' | '；') => eou_defaults::SOFT_TERM_PROB,
        _ => {
            let last = trimmed
                .split_whitespace()
                .last()
                .unwrap_or("")
                .trim_matches(|c: char| !c.is_alphanumeric())
                .to_ascii_lowercase();
            match last.as_str() {
                "um" | "uh" | "er" => eou_defaults::FILLER_PROB,
                "and" | "but" | "or" | "so" | "the" | "to" | "because" => {
                    eou_defaults::CONTINUATION_PROB
                }
                _ => eou_defaults::NORMAL_WORD_PROB,
            }
        }
    }
}

fn score_audio_head(audio_16k: &[f32]) -> f32 {
    if audio_16k.len() < eou_defaults::MIN_AUDIO_SAMPLES {
        return eou_defaults::DEFAULT_PROB;
    }
    let tail_len = (audio_16k.len() / eou_defaults::AUDIO_TAIL_FRACTION_DIV)
        .max(eou_defaults::AUDIO_TAIL_MIN_SAMPLES)
        .min(audio_16k.len());
    let body_rms = rms_energy(&audio_16k[..audio_16k.len() - tail_len]);
    let tail_rms = rms_energy(&audio_16k[audio_16k.len() - tail_len..]);
    if body_rms < eou_defaults::AUDIO_SILENCE_EPS {
        return eou_defaults::DEFAULT_PROB;
    }
    let ratio = (tail_rms / body_rms).clamp(0.0, eou_defaults::AUDIO_RATIO_CLAMP_MAX);
    (1.0 - eou_defaults::AUDIO_DECAY_SLOPE * ratio)
        .clamp(eou_defaults::AUDIO_PROB_MIN, eou_defaults::AUDIO_PROB_MAX)
}
