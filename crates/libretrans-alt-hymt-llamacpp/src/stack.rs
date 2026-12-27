use std::sync::atomic::Ordering;

use libretrans_core::audio::{rms_energy, BluetoothAudioProfile};
use libretrans_core::eou::sigmoid_lerp;
use libretrans_core::pipeline::{
    AcceleratorTarget, PipelineError, PipelineMetrics, QuantizationProfile, StackCapabilities,
    StackKind, StackStageSummary, ThermalStatus, TranslationRequest, TranslationStack, TurnOutput,
};
use libretrans_core::runtime::{
    dispatch_real_turn, real_inference_enabled, RealWorkerClient,
};
use libretrans_core::state::SessionState;
use libretrans_core::types::{DurationMs, ItemId, Millis, MonoF32At24k, ResponseId};

use crate::defaults;
use crate::hymt::{HexagonHtpPrefillPlan, HyMtQuantProfile, HyMtTranslator, HyMtVersion};
use crate::kokoro::{KokoroConfig, KokoroTts};
use crate::whisper::{WhisperCppStt, WhisperRunnerDescriptor};

pub const STACK_ID: &str = defaults::STACK_ID;
pub const OPT_IN_ENV: &str = defaults::OPT_IN_ENV;

pub fn is_enabled_in_env() -> bool {
    if libretrans_core::defaults::env_flag_enabled(OPT_IN_ENV) {
        return true;
    }
    std::env::var(libretrans_core::defaults::env::LIBRETRANS_STACK)
        .ok()
        .and_then(|v| StackKind::parse(&v))
        .map(|kind| kind == StackKind::AltHyMtLlamaCpp)
        .unwrap_or(false)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HyMtLlamaCppConfig {
    pub enabled: bool,
    pub quant_profile: HyMtQuantProfile,
    pub use_hexagon_prefill: bool,
    pub hy_mt_version: HyMtVersion,
    pub kokoro_voice: String,
}

impl Default for HyMtLlamaCppConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            quant_profile: HyMtQuantProfile::Sherry125Bit,
            use_hexagon_prefill: true,
            hy_mt_version: HyMtVersion::HyMt2_1_8B,
            kokoro_voice: defaults::kokoro::DEFAULT_VOICE.to_string(),
        }
    }
}

impl HyMtLlamaCppConfig {
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        cfg.enabled = is_enabled_in_env();
        if let Ok(val) = std::env::var(defaults::env::HYMT_QUANT_PROFILE) {
            if let Some(q) = HyMtQuantProfile::parse(&val) {
                cfg.quant_profile = q;
            }
        }
        if let Ok(val) = std::env::var(defaults::env::HYMT_VERSION) {
            if let Some(v) = HyMtVersion::parse(&val) {
                cfg.hy_mt_version = v;
            }
        }
        if std::env::var(defaults::env::HYMT_HEXAGON_PREFILL).is_ok() {
            cfg.use_hexagon_prefill =
                libretrans_core::defaults::env_flag_enabled(defaults::env::HYMT_HEXAGON_PREFILL);
        }
        if let Ok(val) = std::env::var(defaults::env::KOKORO_VOICE) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                cfg.kokoro_voice = trimmed.to_string();
            }
        }
        cfg
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BleRelayDescriptor {
    pub service_uuid: &'static str,
    pub tx_char_uuid: &'static str,
    pub rx_char_uuid: &'static str,
    pub mtu_bytes: u16,
    pub peer_connected: bool,
    pub active_profile: BluetoothAudioProfile,
}

impl Default for BleRelayDescriptor {
    fn default() -> Self {
        Self {
            service_uuid: defaults::ble::GATT_SERVICE_UUID,
            tx_char_uuid: defaults::ble::GATT_TX_CHAR_UUID,
            rx_char_uuid: defaults::ble::GATT_RX_CHAR_UUID,
            mtu_bytes: defaults::ble::DEFAULT_MTU_BYTES,
            peer_connected: false,
            active_profile: BluetoothAudioProfile::AsymmetricPhoneMicA2dpOut,
        }
    }
}

impl BleRelayDescriptor {
    pub fn negotiate(
        &mut self,
        req: &TranslationRequest,
    ) -> BluetoothAudioProfile {
        let profile = req
            .bt_policy
            .negotiate(req.peer_supports_le_audio, req.has_nearby_peer);
        self.active_profile = profile;
        self.peer_connected = matches!(profile, BluetoothAudioProfile::DualPhoneBleRelay);
        profile
    }
}

pub struct HyMtLlamaCppStack {
    cfg: HyMtLlamaCppConfig,
    whisper: WhisperCppStt,
    hymt: HyMtTranslator,
    kokoro: KokoroTts,
    ble_relay: BleRelayDescriptor,
    state: SessionState,
    turn_counter: u64,
    active_quant: HyMtQuantProfile,
    last_prefill_plan: Option<HexagonHtpPrefillPlan>,
    worker: Option<RealWorkerClient>,
}

impl HyMtLlamaCppStack {
    pub fn new(cfg: HyMtLlamaCppConfig) -> Result<Self, PipelineError> {
        if !cfg.enabled {
            return Err(PipelineError::Disabled {
                stack: STACK_ID,
                env_var: OPT_IN_ENV,
            });
        }
        let mut state = SessionState::new();
        let _ = state.activate(Millis::zero());
        let kokoro_cfg = KokoroConfig {
            default_voice: cfg.kokoro_voice.clone(),
            ..KokoroConfig::default()
        };
        let active_quant = cfg.quant_profile;
        let hymt = HyMtTranslator::new(
            cfg.hy_mt_version,
            cfg.quant_profile,
            cfg.use_hexagon_prefill,
        );
        let worker = if real_inference_enabled() {
            Some(RealWorkerClient::new(StackKind::AltHyMtLlamaCpp))
        } else {
            None
        };
        Ok(Self {
            cfg,
            whisper: WhisperCppStt::new(WhisperRunnerDescriptor::default()),
            hymt,
            kokoro: KokoroTts::new(kokoro_cfg),
            ble_relay: BleRelayDescriptor::default(),
            state,
            turn_counter: 0,
            active_quant,
            last_prefill_plan: None,
            worker,
        })
    }

    pub fn from_env() -> Result<Self, PipelineError> {
        Self::new(HyMtLlamaCppConfig::from_env())
    }

    pub fn capabilities_descriptor() -> StackCapabilities {
        StackCapabilities {
            kind: StackKind::AltHyMtLlamaCpp,
            enabled_by_default: defaults::capabilities::ENABLED_BY_DEFAULT,
            accelerator: AcceleratorTarget::QualcommHexagonHtp,
            quantization: QuantizationProfile::Sub2BitSherry,
            streaming_stt: defaults::capabilities::STREAMING_STT,
            unified_speech_to_speech: defaults::capabilities::UNIFIED_SPEECH_TO_SPEECH,
            supports_voice_cloning: defaults::capabilities::SUPPORTS_VOICE_CLONING,
            supports_barge_in: defaults::capabilities::SUPPORTS_BARGE_IN,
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

    pub fn config(&self) -> &HyMtLlamaCppConfig {
        &self.cfg
    }

    pub fn active_quant_profile(&self) -> HyMtQuantProfile {
        self.active_quant
    }

    pub fn ble_relay(&self) -> &BleRelayDescriptor {
        &self.ble_relay
    }

    pub fn session_state(&self) -> &SessionState {
        &self.state
    }

    pub fn last_prefill_plan(&self) -> Option<&HexagonHtpPrefillPlan> {
        self.last_prefill_plan.as_ref()
    }

    pub fn whisper(&self) -> &WhisperCppStt {
        &self.whisper
    }

    pub fn translator(&self) -> &HyMtTranslator {
        &self.hymt
    }

    pub fn tts(&self) -> &KokoroTts {
        &self.kokoro
    }
}

impl TranslationStack for HyMtLlamaCppStack {
    fn kind(&self) -> StackKind {
        StackKind::AltHyMtLlamaCpp
    }

    fn capabilities(&self) -> StackCapabilities {
        let mut caps = Self::capabilities_descriptor();
        caps.quantization = self.active_quant.to_core_quantization();
        caps
    }

    fn is_enabled(&self) -> bool {
        self.cfg.enabled
    }

    fn translate_turn(&mut self, req: &TranslationRequest) -> Result<TurnOutput, PipelineError> {
        if let Some(worker) = self.worker.as_mut() {
            let quant = match self.cfg.quant_profile {
                HyMtQuantProfile::Sherry125Bit => "sherry_1.25bit",
                HyMtQuantProfile::Q4KM => "q4_k_m",
                HyMtQuantProfile::Q80 => "q8_0",
            };
            let extra = [("quant_profile", quant)];
            return dispatch_real_turn(
                worker,
                StackKind::AltHyMtLlamaCpp,
                &mut self.state,
                &mut self.turn_counter,
                req,
                &extra,
            );
        }
        let dur_ms = req.audio.duration_ms().raw();
        if dur_ms < defaults::whisper::VAD_MIN_SPEECH_MS {
            return Err(PipelineError::AudioTooShort {
                ms: dur_ms,
                min_ms: defaults::whisper::VAD_MIN_SPEECH_MS,
            });
        }

        self.turn_counter += 1;
        let item_id = ItemId::new(format!("item_{}", self.turn_counter));
        let resp_id = ResponseId::new(format!("resp_{}", self.turn_counter));

        self.kokoro.reset();
        let _ = self
            .state
            .on_vad_speech_started(item_id.clone(), Millis::zero());
        let _ = self
            .state
            .on_vad_speech_stopped(item_id.clone(), Millis(dur_ms));

        let stt_res = self
            .whisper
            .transcribe(&req.audio, &req.source_lang, req.transcript_hint.as_deref());
        let effective_source = stt_res.detected_lang.clone();

        let negotiated_bt = self.ble_relay.negotiate(req);
        let (eou_prob, delay_ms) = evaluate_eou(&stt_res.text, req.audio.samples());

        let suppress_backchannel = stt_res.gated_silence
            || stt_res.text.is_empty()
            || dur_ms < defaults::eou::MIN_SPEECH_FOR_RESPONSE_MS;

        let (stt_penalty, tts_penalty) = thermal_penalties(req.thermal);
        let stt_ms = self.whisper.descriptor().backend.estimated_latency_ms() + stt_penalty;

        if suppress_backchannel {
            let (spec, plan, downgraded) = self.hymt.effective_plan(req.thermal);
            self.active_quant = spec.quant;
            self.last_prefill_plan = Some(plan);
            let _ = self.state.resp_retire();
            let total_ms = defaults::metrics::VAD_MS + stt_ms + defaults::eou::EOU_LATENCY_MS;
            return Ok(TurnOutput {
                stack: self.kind(),
                source_transcript: stt_res.text,
                translated_text: String::new(),
                emitted_clauses: Vec::new(),
                audio_24k: MonoF32At24k::default(),
                eou_probability: eou_prob,
                committed_delay_ms: DurationMs(delay_ms),
                negotiated_bt,
                metrics: PipelineMetrics {
                    vad_ms: defaults::metrics::VAD_MS,
                    stt_ms,
                    eou_ms: defaults::eou::EOU_LATENCY_MS,
                    translation_ms: 0,
                    tts_first_chunk_ms: 0,
                    first_audio_ms: 0,
                    total_ms,
                    peak_ram_mb: spec.total_stack_ram_mb,
                    thermal_throttled: downgraded || req.thermal >= ThermalStatus::Serious,
                },
                bailed_backchannel: true,
            });
        }

        let trans_res = self.hymt.translate_streaming(
            &stt_res.text,
            &effective_source,
            &req.target_lang,
            req.thermal,
        )?;
        self.active_quant = trans_res.active_quant;
        self.last_prefill_plan = Some(trans_res.prefill_plan.clone());

        self.state
            .resp_promote_or_create(resp_id, item_id)
            .map_err(|_| PipelineError::BargeInInterrupted)?;
        let played = self
            .state
            .resp_advance_streaming()
            .map_err(|_| PipelineError::BargeInInterrupted)?;

        let synth = self.kokoro.synthesize_clauses(
            &trans_res.clauses,
            req.voice.as_deref(),
            &req.target_lang,
        );
        if synth.cancelled_mid_stream {
            let _ = self.state.resp_retire();
            return Err(PipelineError::BargeInInterrupted);
        }

        played.store(synth.audio_24k.duration_ms().raw(), Ordering::Release);

        let ble_overhead = if negotiated_bt == BluetoothAudioProfile::DualPhoneBleRelay {
            defaults::ble::RELAY_OVERHEAD_MS
        } else {
            0
        };
        let tts_first_chunk_ms =
            defaults::kokoro::FIRST_CHUNK_LATENCY_MS + tts_penalty + ble_overhead;
        let translation_ms = trans_res.spec.estimated_translation_ms;
        let first_audio_ms = defaults::metrics::VAD_MS
            + stt_ms
            + defaults::eou::EOU_LATENCY_MS
            + translation_ms
            + tts_first_chunk_ms;
        let total_ms = first_audio_ms + defaults::metrics::TAIL_STREAM_OVERHEAD_MS;

        Ok(TurnOutput {
            stack: self.kind(),
            source_transcript: stt_res.text,
            translated_text: trans_res.translated_text,
            emitted_clauses: trans_res.clauses,
            audio_24k: synth.audio_24k,
            eou_probability: eou_prob,
            committed_delay_ms: DurationMs(delay_ms),
            negotiated_bt,
            metrics: PipelineMetrics {
                vad_ms: defaults::metrics::VAD_MS,
                stt_ms,
                eou_ms: defaults::eou::EOU_LATENCY_MS,
                translation_ms,
                tts_first_chunk_ms,
                first_audio_ms,
                total_ms,
                peak_ram_mb: trans_res.spec.total_stack_ram_mb,
                thermal_throttled: trans_res.thermal_downgraded
                    || req.thermal >= ThermalStatus::Serious,
            },
            bailed_backchannel: false,
        })
    }

    fn interrupt_barge_in(&mut self) -> u64 {
        self.kokoro.cancel();
        let next_item = ItemId::new(format!("item_barge_{}", self.turn_counter + 1));
        self.state
            .on_vad_speech_started(next_item, Millis::zero())
            .ok()
            .flatten()
            .map(|(_, played_ms)| played_ms)
            .unwrap_or(0)
    }

    fn reset(&mut self) {
        self.hymt.reset();
        self.kokoro.reset();
        self.active_quant = self.cfg.quant_profile;
        self.ble_relay = BleRelayDescriptor::default();
        self.last_prefill_plan = None;
        let _ = self.state.resp_retire();
    }
}

fn thermal_penalties(thermal: ThermalStatus) -> (u32, u32) {
    match thermal {
        ThermalStatus::Nominal | ThermalStatus::Fair => (0, 0),
        ThermalStatus::Serious => (
            defaults::metrics::THERMAL_SERIOUS_STT_PENALTY_MS,
            defaults::metrics::THERMAL_SERIOUS_TTS_PENALTY_MS,
        ),
        ThermalStatus::Critical => (
            defaults::metrics::THERMAL_CRITICAL_STT_PENALTY_MS,
            defaults::metrics::THERMAL_CRITICAL_TTS_PENALTY_MS,
        ),
    }
}

fn evaluate_eou(transcript: &str, audio_16k: &[f32]) -> (f32, u64) {
    let p_punct = score_punctuation_clause(transcript);
    let p_silence = score_tail_silence(audio_16k);
    let p = (defaults::eou::WEIGHT_PUNCTUATION * p_punct
        + defaults::eou::WEIGHT_SILENCE * p_silence)
        .clamp(0.0, 1.0);
    let delay = sigmoid_lerp(
        p,
        defaults::eou::P_THRESHOLD,
        defaults::eou::P_MAX,
        defaults::eou::MAX_DELAY_MS,
        defaults::eou::MIN_DELAY_MS,
    )
    .min(defaults::eou::SILENCE_HARD_CAP_MS);
    (p, delay)
}

fn score_punctuation_clause(transcript: &str) -> f32 {
    let trimmed = transcript.trim();
    if trimmed.is_empty() {
        return defaults::eou::SCORE_EMPTY_TEXT;
    }
    match trimmed.chars().last() {
        Some('.' | '!' | '?' | '。' | '！' | '？') => defaults::eou::SCORE_STRONG_TERMINATOR,
        Some(',' | ';' | ':' | '，' | '；') => defaults::eou::SCORE_SOFT_TERMINATOR,
        _ => {
            let last_word = trimmed
                .split_whitespace()
                .last()
                .unwrap_or("")
                .trim_matches(|c: char| !c.is_alphanumeric())
                .to_ascii_lowercase();
            match last_word.as_str() {
                "um" | "uh" | "er" => defaults::eou::SCORE_FILLER,
                "and" | "but" | "or" | "so" | "the" | "to" | "because" | "that" => {
                    defaults::eou::SCORE_CONTINUATION
                }
                _ => defaults::eou::SCORE_NEUTRAL_TEXT,
            }
        }
    }
}

fn score_tail_silence(audio_16k: &[f32]) -> f32 {
    if audio_16k.len() < defaults::eou::MIN_TAIL_SAMPLES * 2 {
        return 0.50;
    }
    let tail_len = (audio_16k.len() / 5)
        .max(defaults::eou::MIN_TAIL_SAMPLES)
        .min(audio_16k.len());
    let body_rms = rms_energy(&audio_16k[..audio_16k.len() - tail_len]);
    let tail_rms = rms_energy(&audio_16k[audio_16k.len() - tail_len..]);
    if body_rms < defaults::eou::MIN_BODY_RMS {
        return 0.50;
    }
    let ratio = (tail_rms / body_rms).clamp(0.0, defaults::eou::TAIL_RATIO_CLAMP_MAX);
    (1.0 - defaults::eou::TAIL_SILENCE_FACTOR * ratio)
        .clamp(defaults::eou::SILENCE_SCORE_MIN, defaults::eou::SILENCE_SCORE_MAX)
}
