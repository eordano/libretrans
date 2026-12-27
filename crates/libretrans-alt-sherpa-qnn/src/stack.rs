use std::sync::atomic::Ordering;

use libretrans_core::audio::BluetoothAudioProfile;
use libretrans_core::defaults as core_defaults;
use libretrans_core::pipeline::{
    AcceleratorTarget, PipelineError, PipelineMetrics, QuantizationProfile, StackCapabilities,
    StackKind, StackStageSummary, ThermalStatus, TranslationRequest, TranslationStack, TurnOutput,
};
use libretrans_core::runtime::{
    dispatch_real_turn, real_inference_enabled, RealWorkerClient,
};
use libretrans_core::state::SessionState;
use libretrans_core::types::{ItemId, Millis, MonoF32At24k, ResponseId};

use crate::asr::{ZipformerAsrConfig, ZipformerStreamingAsr};
use crate::defaults::{
    capabilities as cap_defaults, env as env_defaults, metrics as metric_defaults,
    models as model_defaults, qnn as qnn_defaults,
};
use crate::nmt::{CompactNmtConfig, CompactNmtEngine, CompactNmtTranslator};
use crate::qnn::{QnnExecutionContext, SnapdragonSoc};
use crate::tts::{SherpaClauseTts, SherpaTtsConfig, SherpaTtsEngine};

pub fn is_enabled_in_env() -> bool {
    if core_defaults::env_flag_enabled(crate::OPT_IN_ENV) {
        return true;
    }
    std::env::var(core_defaults::env::LIBRETRANS_STACK)
        .ok()
        .and_then(|v| StackKind::parse(&v))
        == Some(StackKind::AltSherpaQnn)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SherpaQnnConfig {
    pub enabled: bool,
    pub soc: SnapdragonSoc,
    pub chunk_window_ms: u32,
    pub nmt_backend: CompactNmtEngine,
    pub model_dir: String,
}

impl Default for SherpaQnnConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            soc: SnapdragonSoc::default(),
            chunk_window_ms: qnn_defaults::DEFAULT_CHUNK_WINDOW_MS,
            nmt_backend: CompactNmtEngine::default(),
            model_dir: model_defaults::DEFAULT_MODEL_DIR.to_string(),
        }
    }
}

impl SherpaQnnConfig {
    pub fn from_env() -> Self {
        let soc = std::env::var(env_defaults::SOC)
            .ok()
            .and_then(|v| SnapdragonSoc::parse(&v))
            .unwrap_or_default();
        let chunk_window_ms = std::env::var(env_defaults::CHUNK_WINDOW_MS)
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .map(|ms| {
                ms.clamp(
                    qnn_defaults::MIN_CHUNK_WINDOW_MS,
                    qnn_defaults::MAX_CHUNK_WINDOW_MS,
                )
            })
            .unwrap_or(qnn_defaults::DEFAULT_CHUNK_WINDOW_MS);
        let nmt_backend = std::env::var(env_defaults::NMT_BACKEND)
            .ok()
            .and_then(|v| CompactNmtEngine::parse(&v))
            .unwrap_or_default();
        let model_dir = std::env::var(core_defaults::env::LIBRETRANS_MODELS_DIR)
            .unwrap_or_else(|_| model_defaults::DEFAULT_MODEL_DIR.to_string());
        Self {
            enabled: is_enabled_in_env(),
            soc,
            chunk_window_ms,
            nmt_backend,
            model_dir,
        }
    }
}

pub struct SherpaQnnStack {
    cfg: SherpaQnnConfig,
    qnn: QnnExecutionContext,
    asr: ZipformerStreamingAsr,
    nmt: CompactNmtTranslator,
    tts: SherpaClauseTts,
    state: SessionState,
    turn_counter: u64,
    last_chunk_window_ms: u32,
    worker: Option<RealWorkerClient>,
}

impl SherpaQnnStack {
    pub fn new(cfg: SherpaQnnConfig) -> Result<Self, PipelineError> {
        if !cfg.enabled {
            return Err(PipelineError::Disabled {
                stack: crate::STACK_ID,
                env_var: crate::OPT_IN_ENV,
            });
        }
        if cfg.chunk_window_ms < qnn_defaults::MIN_CHUNK_WINDOW_MS
            || cfg.chunk_window_ms > qnn_defaults::MAX_CHUNK_WINDOW_MS
        {
            return Err(PipelineError::InvalidConfig(format!(
                "chunk_window_ms {} out of range {}..={}",
                cfg.chunk_window_ms,
                qnn_defaults::MIN_CHUNK_WINDOW_MS,
                qnn_defaults::MAX_CHUNK_WINDOW_MS
            )));
        }

        let qnn = QnnExecutionContext::new(cfg.soc, cfg.model_dir.clone(), cfg.chunk_window_ms);
        let asr = ZipformerStreamingAsr::new(ZipformerAsrConfig::default());
        let nmt = CompactNmtTranslator::new(CompactNmtConfig {
            preferred_engine: cfg.nmt_backend,
            ..CompactNmtConfig::default()
        });
        let tts_engine = std::env::var(env_defaults::TTS_ENGINE)
            .ok()
            .and_then(|v| SherpaTtsEngine::parse(&v))
            .unwrap_or_default();
        let tts = SherpaClauseTts::new(SherpaTtsConfig {
            engine: tts_engine,
            ..SherpaTtsConfig::default()
        });
        let mut state = SessionState::new();
        let _ = state.activate(Millis::zero());
        let last_chunk_window_ms = cfg.chunk_window_ms;
        let worker = if real_inference_enabled() {
            Some(RealWorkerClient::new(StackKind::AltSherpaQnn))
        } else {
            None
        };

        Ok(Self {
            cfg,
            qnn,
            asr,
            nmt,
            tts,
            state,
            turn_counter: 0,
            last_chunk_window_ms,
            worker,
        })
    }

    pub fn from_env() -> Result<Self, PipelineError> {
        Self::new(SherpaQnnConfig::from_env())
    }

    pub fn capabilities_descriptor() -> StackCapabilities {
        StackCapabilities {
            kind: StackKind::AltSherpaQnn,
            enabled_by_default: false,
            accelerator: AcceleratorTarget::QualcommHexagonHtp,
            quantization: QuantizationProfile::Int8PerChannel,
            streaming_stt: true,
            unified_speech_to_speech: false,
            supports_voice_cloning: false,
            supports_barge_in: true,
            preferred_bluetooth: BluetoothAudioProfile::AsymmetricPhoneMicA2dpOut,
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

    pub fn config(&self) -> &SherpaQnnConfig {
        &self.cfg
    }

    pub fn qnn(&self) -> &QnnExecutionContext {
        &self.qnn
    }

    pub fn session_state(&self) -> &SessionState {
        &self.state
    }

    pub fn tts(&self) -> &SherpaClauseTts {
        &self.tts
    }

    pub fn effective_chunk_window_ms(&self, thermal: ThermalStatus) -> u32 {
        self.qnn.effective_chunk_window_ms(thermal)
    }

    pub fn last_chunk_window_ms(&self) -> u32 {
        self.last_chunk_window_ms
    }

    pub fn start_active_playback(&mut self, played_ms: u64) -> Result<(), PipelineError> {
        self.turn_counter += 1;
        let item_id = ItemId::new(format!("item_{}", self.turn_counter));
        let resp_id = ResponseId::new(format!("resp_{}", self.turn_counter));
        let _ = self
            .state
            .on_vad_speech_stopped(item_id.clone(), Millis::zero());
        let _ = self.state.resp_promote_or_create(resp_id, item_id);
        let played = self
            .state
            .resp_advance_streaming()
            .map_err(|_| PipelineError::BargeInInterrupted)?;
        played.store(played_ms, Ordering::Release);
        self.tts.reset();
        Ok(())
    }

    fn thermal_penalty_ms(thermal: ThermalStatus) -> u32 {
        match thermal {
            ThermalStatus::Nominal => 0,
            ThermalStatus::Fair => metric_defaults::THERMAL_PENALTY_FAIR_MS,
            ThermalStatus::Serious => metric_defaults::THERMAL_PENALTY_SERIOUS_MS,
            ThermalStatus::Critical => metric_defaults::THERMAL_PENALTY_CRITICAL_MS,
        }
    }
}

impl TranslationStack for SherpaQnnStack {
    fn kind(&self) -> StackKind {
        StackKind::AltSherpaQnn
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
                stack: crate::STACK_ID,
                env_var: crate::OPT_IN_ENV,
            });
        }
        if let Some(worker) = self.worker.as_mut() {
            let chunk_s = self.qnn.effective_chunk_window_ms(req.thermal).to_string();
            let extra = [("chunk_window_ms", chunk_s.as_str())];
            return dispatch_real_turn(
                worker,
                StackKind::AltSherpaQnn,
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

        let chunk_window_ms = self.qnn.effective_chunk_window_ms(req.thermal);
        self.last_chunk_window_ms = chunk_window_ms;

        let _ = self
            .state
            .on_vad_speech_started(item_id.clone(), Millis::zero());
        let _ = self
            .state
            .on_vad_speech_stopped(item_id.clone(), Millis(dur_ms));

        let asr_res = self.asr.recognize_streaming(
            &req.audio,
            &req.source_lang,
            req.transcript_hint.as_deref(),
            chunk_window_ms,
        );
        let negotiated_bt = req
            .bt_policy
            .negotiate(req.peer_supports_le_audio, req.has_nearby_peer);

        let soc_mult = self.cfg.soc.latency_multiplier();
        let thermal_penalty = Self::thermal_penalty_ms(req.thermal);
        let throttled = req.thermal >= ThermalStatus::Serious;
        let stt_ms = ((metric_defaults::STT_BASE_MS as f32) * soc_mult).round() as u32
            + thermal_penalty;

        if asr_res.endpoint.suppress_backchannel || asr_res.transcript.is_empty() {
            let _ = self.state.resp_retire();
            return Ok(TurnOutput {
                stack: self.kind(),
                source_transcript: asr_res.transcript,
                translated_text: String::new(),
                emitted_clauses: Vec::new(),
                audio_24k: MonoF32At24k::default(),
                eou_probability: asr_res.endpoint.probability,
                committed_delay_ms: asr_res.endpoint.committed_delay_ms,
                negotiated_bt,
                metrics: PipelineMetrics {
                    vad_ms: metric_defaults::VAD_MS,
                    stt_ms,
                    eou_ms: metric_defaults::EOU_MS,
                    translation_ms: 0,
                    tts_first_chunk_ms: 0,
                    first_audio_ms: 0,
                    total_ms: metric_defaults::VAD_MS + stt_ms + metric_defaults::EOU_MS,
                    peak_ram_mb: cap_defaults::ESTIMATED_RAM_MB,
                    thermal_throttled: throttled,
                },
                bailed_backchannel: true,
            });
        }

        let _ = self.state.resp_promote_or_create(resp_id, item_id);
        let played = self
            .state
            .resp_advance_streaming()
            .map_err(|_| PipelineError::BargeInInterrupted)?;

        let translation =
            self.nmt
                .translate_streaming(&asr_res.transcript, &req.source_lang, &req.target_lang)?;

        self.tts.reset();
        let audio_24k = self
            .tts
            .synthesize_clauses(&translation.clauses, req.voice.as_deref());
        played.store(audio_24k.duration_ms().raw(), Ordering::Release);
        let _ = self.state.resp_retire();

        let translation_ms =
            ((translation.latency_ms as f32) * soc_mult).round() as u32 + thermal_penalty / 2;
        let tts_first_chunk_ms =
            ((metric_defaults::TTS_FIRST_CHUNK_MS as f32) * soc_mult).round() as u32;
        let streaming_stt_tail = stt_ms / metric_defaults::STREAMING_OVERLAP_DIVISOR;
        let first_audio_ms = metric_defaults::VAD_MS
            + streaming_stt_tail
            + metric_defaults::EOU_MS
            + translation_ms
            + tts_first_chunk_ms;
        let total_ms = metric_defaults::VAD_MS
            + stt_ms
            + metric_defaults::EOU_MS
            + translation_ms
            + tts_first_chunk_ms;

        Ok(TurnOutput {
            stack: self.kind(),
            source_transcript: asr_res.transcript,
            translated_text: translation.translated_text,
            emitted_clauses: translation.clauses,
            audio_24k,
            eou_probability: asr_res.endpoint.probability,
            committed_delay_ms: asr_res.endpoint.committed_delay_ms,
            negotiated_bt,
            metrics: PipelineMetrics {
                vad_ms: metric_defaults::VAD_MS,
                stt_ms,
                eou_ms: metric_defaults::EOU_MS,
                translation_ms,
                tts_first_chunk_ms,
                first_audio_ms,
                total_ms,
                peak_ram_mb: cap_defaults::ESTIMATED_RAM_MB,
                thermal_throttled: throttled,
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
        self.nmt.reset();
        self.tts.reset();
        let _ = self.state.resp_retire();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use libretrans_core::audio::{synth_speech_like_16k, BluetoothRoutingPolicy};
    use libretrans_core::state::{RespPhase, VadPhase};

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn enabled_config() -> SherpaQnnConfig {
        SherpaQnnConfig {
            enabled: true,
            ..SherpaQnnConfig::default()
        }
    }

    #[test]
    fn disabled_by_default_rejection_and_capabilities() {
        let cfg = SherpaQnnConfig::default();
        assert!(!cfg.enabled);
        let err = SherpaQnnStack::new(cfg).err().expect("expected disabled error");
        assert_eq!(
            err,
            PipelineError::Disabled {
                stack: crate::STACK_ID,
                env_var: crate::OPT_IN_ENV,
            }
        );

        let caps = SherpaQnnStack::capabilities_descriptor();
        assert_eq!(caps.kind, StackKind::AltSherpaQnn);
        assert!(!caps.enabled_by_default);
        assert_eq!(caps.accelerator, AcceleratorTarget::QualcommHexagonHtp);
        assert_eq!(caps.quantization, QuantizationProfile::Int8PerChannel);
        assert!(caps.streaming_stt);
        assert_eq!(caps.estimated_ram_mb, 1150);
        assert_eq!(caps.estimated_first_audio_ms, 680);
        assert!((caps.estimated_power_watts - 1.1).abs() < 1e-5);
    }

    #[test]
    fn env_opt_in_enables_via_flag_or_stack_selector() {
        let _guard = ENV_LOCK.lock().unwrap();
        std::env::remove_var(crate::OPT_IN_ENV);
        std::env::remove_var(core_defaults::env::LIBRETRANS_STACK);
        assert!(!is_enabled_in_env());
        assert!(matches!(
            SherpaQnnStack::from_env(),
            Err(PipelineError::Disabled {
                stack: crate::STACK_ID,
                env_var: crate::OPT_IN_ENV,
            })
        ));

        std::env::set_var(crate::OPT_IN_ENV, "1");
        assert!(is_enabled_in_env());
        assert!(SherpaQnnStack::from_env().is_ok());
        std::env::remove_var(crate::OPT_IN_ENV);

        std::env::set_var(core_defaults::env::LIBRETRANS_STACK, crate::STACK_ID);
        assert!(is_enabled_in_env());
        assert!(SherpaQnnStack::from_env().is_ok());
        std::env::remove_var(core_defaults::env::LIBRETRANS_STACK);
    }

    #[test]
    fn full_turn_translation_and_bluetooth_negotiation() {
        let mut stack = SherpaQnnStack::new(enabled_config()).unwrap();
        assert!(stack.is_enabled());
        assert_eq!(stack.kind(), StackKind::AltSherpaQnn);

        let mut req = TranslationRequest::new("en", "es", synth_speech_like_16k(1400, 0.5));
        req.transcript_hint =
            Some("Good afternoon, could you tell me where the gate is?".to_string());
        req.bt_policy = BluetoothRoutingPolicy {
            preferred: BluetoothAudioProfile::LeAudioIsochronousLc3,
            ..BluetoothRoutingPolicy::default()
        };
        req.peer_supports_le_audio = true;

        let out = stack.translate_turn(&req).unwrap();
        assert_eq!(out.stack, StackKind::AltSherpaQnn);
        assert!(!out.bailed_backchannel);
        assert_eq!(
            out.source_transcript,
            "Good afternoon, could you tell me where the gate is?"
        );
        assert!(out.translated_text.contains("[en:es]"));
        assert!(!out.emitted_clauses.is_empty());
        assert!(!out.audio_24k.is_empty());
        assert!(out.eou_probability > 0.9);
        assert_eq!(out.negotiated_bt, BluetoothAudioProfile::LeAudioIsochronousLc3);
        assert!(!out.metrics.thermal_throttled);
        assert_eq!(out.metrics.peak_ram_mb, 1150);
        assert!(stack.session_state().check_invariants().is_ok());
    }

    #[test]
    fn backchannel_suppression_bails_without_tts() {
        let mut stack = SherpaQnnStack::new(enabled_config()).unwrap();
        let mut req = TranslationRequest::new("en", "es", synth_speech_like_16k(320, 0.45));
        req.transcript_hint = Some("uh huh".to_string());

        let out = stack.translate_turn(&req).unwrap();
        assert!(out.bailed_backchannel);
        assert!(out.translated_text.is_empty());
        assert!(out.emitted_clauses.is_empty());
        assert!(out.audio_24k.is_empty());
        assert_eq!(out.metrics.translation_ms, 0);
        assert_eq!(out.metrics.tts_first_chunk_ms, 0);
    }

    #[test]
    fn barge_in_cancellation_retires_active_response_and_preserves_invariants() {
        let mut stack = SherpaQnnStack::new(enabled_config()).unwrap();
        stack.start_active_playback(420).unwrap();
        assert!(matches!(
            stack.session_state().resp,
            RespPhase::Streaming { .. }
        ));
        let epoch_before = stack.session_state().last_epoch;

        let played_ms = stack.interrupt_barge_in();
        assert_eq!(played_ms, 420);
        assert!(stack.tts().is_cancelled());
        assert!(matches!(stack.session_state().resp, RespPhase::None));
        assert!(matches!(stack.session_state().vad, VadPhase::Speaking { .. }));
        assert!(stack.session_state().last_epoch > epoch_before);
        assert!(stack.session_state().check_invariants().is_ok());

        let mut next_req = TranslationRequest::new("en", "fr", synth_speech_like_16k(1200, 0.5));
        next_req.transcript_hint = Some("Wait, let us start over please.".to_string());
        let out = stack.translate_turn(&next_req).unwrap();
        assert!(!out.bailed_backchannel);
        assert!(!out.audio_24k.is_empty());
        assert!(stack.session_state().check_invariants().is_ok());
    }

    #[test]
    fn thermal_widening_scales_chunk_window_and_marks_throttled() {
        let mut stack = SherpaQnnStack::new(enabled_config()).unwrap();
        assert_eq!(stack.effective_chunk_window_ms(ThermalStatus::Nominal), 800);
        assert_eq!(stack.effective_chunk_window_ms(ThermalStatus::Fair), 1000);
        assert_eq!(stack.effective_chunk_window_ms(ThermalStatus::Serious), 1200);
        assert_eq!(stack.effective_chunk_window_ms(ThermalStatus::Critical), 1600);

        let mut nominal_req =
            TranslationRequest::new("en", "de", synth_speech_like_16k(1600, 0.5));
        nominal_req.transcript_hint = Some("The train leaves at nine o'clock.".to_string());
        nominal_req.thermal = ThermalStatus::Nominal;
        let nominal_out = stack.translate_turn(&nominal_req).unwrap();
        assert_eq!(stack.last_chunk_window_ms(), 800);
        assert!(!nominal_out.metrics.thermal_throttled);

        let mut critical_req = nominal_req.clone();
        critical_req.thermal = ThermalStatus::Critical;
        let critical_out = stack.translate_turn(&critical_req).unwrap();
        assert_eq!(stack.last_chunk_window_ms(), 1600);
        assert!(critical_out.metrics.thermal_throttled);
        assert!(critical_out.metrics.total_ms > nominal_out.metrics.total_ms);
    }
}
