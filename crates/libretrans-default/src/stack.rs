use std::sync::atomic::Ordering;

use libretrans_core::audio::BluetoothAudioProfile;
use libretrans_core::defaults;
use libretrans_core::eou::EouConfig;
use libretrans_core::pipeline::{
    AcceleratorTarget, PipelineError, PipelineMetrics, QuantizationProfile, StackCapabilities,
    StackKind, StackStageSummary, ThermalStatus, TranslationRequest, TranslationStack, TurnOutput,
};
use libretrans_core::runtime::{
    dispatch_real_turn, real_inference_enabled, RealWorkerClient,
};
use libretrans_core::state::SessionState;
use libretrans_core::types::{DurationMs, ItemId, Millis, MonoF32At24k, ResponseId};

use crate::cohere::{CohereSttConfig, CohereTranscribeStt};
use crate::llm::{TranslationLlm, TranslationLlmConfig};
use crate::qwen3_tts::{Qwen3Tts, Qwen3TtsConfig};
use crate::silero::{SileroVad, SileroVadConfig};
use crate::turn_taking::TurnTakingGate;

#[derive(Clone, Debug, Default)]
pub struct DefaultStackConfig {
    pub vad: SileroVadConfig,
    pub stt: CohereSttConfig,
    pub eou: EouConfig,
    pub llm: TranslationLlmConfig,
    pub tts: Qwen3TtsConfig,
}

pub struct DefaultStack {
    vad: SileroVad,
    stt: CohereTranscribeStt,
    eou: TurnTakingGate,
    llm: TranslationLlm,
    tts: Qwen3Tts,
    state: SessionState,
    turn_counter: u64,
    worker: Option<RealWorkerClient>,
}

impl DefaultStack {
    pub fn new(cfg: DefaultStackConfig) -> Self {
        let mut state = SessionState::new();
        let _ = state.activate(Millis::zero());
        let worker = if real_inference_enabled() {
            Some(RealWorkerClient::new(StackKind::DefaultSileroCohereEouLlmQwen3Tts))
        } else {
            None
        };
        Self {
            vad: SileroVad::new(cfg.vad),
            stt: CohereTranscribeStt::new(cfg.stt),
            eou: TurnTakingGate::new(cfg.eou),
            llm: TranslationLlm::new(cfg.llm),
            tts: Qwen3Tts::new(cfg.tts),
            state,
            turn_counter: 0,
            worker,
        }
    }

    pub fn from_env() -> Self {
        Self::new(DefaultStackConfig::default())
    }
}

impl TranslationStack for DefaultStack {
    fn kind(&self) -> StackKind {
        StackKind::DefaultSileroCohereEouLlmQwen3Tts
    }

    fn capabilities(&self) -> StackCapabilities {
        StackCapabilities {
            kind: self.kind(),
            enabled_by_default: true,
            accelerator: AcceleratorTarget::CudaGpu,
            quantization: QuantizationProfile::MixedInt4Int8,
            streaming_stt: false,
            unified_speech_to_speech: false,
            supports_voice_cloning: true,
            supports_barge_in: true,
            preferred_bluetooth: BluetoothAudioProfile::AsymmetricPhoneMicA2dpOut,
            estimated_ram_mb: 2800,
            estimated_first_audio_ms: 1100,
            estimated_power_watts: 2.2,
            stages: StackStageSummary {
                vad: "Silero VAD v5 ONNX (64-sample context)",
                stt: "Cohere Transcribe STT",
                turn_taking: "LiveKit text + Smart-Turn-v3 Gated Fusion EOU",
                translation: "Streaming Translation LLM (clause-chunked)",
                tts: "Qwen3-TTS 12Hz Talker + 16-RVQ Vocoder",
            },
        }
    }

    fn is_enabled(&self) -> bool {
        true
    }

    fn translate_turn(&mut self, req: &TranslationRequest) -> Result<TurnOutput, PipelineError> {
        if let Some(worker) = self.worker.as_mut() {
            return dispatch_real_turn(
                worker,
                StackKind::DefaultSileroCohereEouLlmQwen3Tts,
                &mut self.state,
                &mut self.turn_counter,
                req,
                &[],
            );
        }
        let dur_ms = req.audio.duration_ms().raw();
        if dur_ms < defaults::vad::MIN_SPEECH_MS {
            return Err(PipelineError::AudioTooShort {
                ms: dur_ms,
                min_ms: defaults::vad::MIN_SPEECH_MS,
            });
        }
        self.turn_counter += 1;
        let item_id = ItemId::new(format!("item_{}", self.turn_counter));
        let resp_id = ResponseId::new(format!("resp_{}", self.turn_counter));

        let spans = self.vad.detect_spans(req.audio.samples());
        let speech_slice = if let Some(first) = spans.first() {
            let end = spans.last().map(|s| s.end_sample).unwrap_or(first.end_sample);
            &req.audio.samples()[first.start_sample..end.min(req.audio.len())]
        } else {
            req.audio.samples()
        };

        let _ = self
            .state
            .on_vad_speech_started(item_id.clone(), Millis::zero());
        let _ = self
            .state
            .on_vad_speech_stopped(item_id.clone(), Millis(dur_ms));

        let stt_res = self
            .stt
            .transcribe(&req.audio, &req.source_lang, req.transcript_hint.as_deref());
        let verdict = self.eou.evaluate(&stt_res.text, speech_slice);
        let negotiated_bt = req
            .bt_policy
            .negotiate(req.peer_supports_le_audio, req.has_nearby_peer);

        if verdict.suppress_backchannel || stt_res.text.is_empty() {
            let _ = self.state.resp_retire();
            return Ok(TurnOutput {
                stack: self.kind(),
                source_transcript: stt_res.text,
                translated_text: String::new(),
                emitted_clauses: Vec::new(),
                audio_24k: MonoF32At24k::default(),
                eou_probability: verdict.probability,
                committed_delay_ms: verdict.delay_ms,
                negotiated_bt,
                metrics: PipelineMetrics {
                    vad_ms: 8,
                    stt_ms: 190,
                    eou_ms: 35,
                    translation_ms: 0,
                    tts_first_chunk_ms: 0,
                    first_audio_ms: 0,
                    total_ms: 233,
                    peak_ram_mb: 2800,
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

        let (translated, clauses) =
            self.llm
                .translate_streaming(&stt_res.text, &req.source_lang, &req.target_lang);
        let audio_24k = self.tts.synthesize_clauses(&clauses, req.voice.as_deref());
        played.store(audio_24k.duration_ms().raw(), Ordering::Release);
        let _ = self.state.resp_retire();

        let throttled = req.thermal >= ThermalStatus::Serious;
        let penalty = if throttled { 180 } else { 0 };
        Ok(TurnOutput {
            stack: self.kind(),
            source_transcript: stt_res.text,
            translated_text: translated,
            emitted_clauses: clauses,
            audio_24k,
            eou_probability: verdict.probability,
            committed_delay_ms: DurationMs(verdict.delay_ms.raw()),
            negotiated_bt,
            metrics: PipelineMetrics {
                vad_ms: 8,
                stt_ms: 240 + penalty,
                eou_ms: 42,
                translation_ms: 320 + penalty,
                tts_first_chunk_ms: 210,
                first_audio_ms: 820 + penalty * 2,
                total_ms: 1080 + penalty * 2,
                peak_ram_mb: 2800,
                thermal_throttled: throttled,
            },
            bailed_backchannel: false,
        })
    }

    fn interrupt_barge_in(&mut self) -> u64 {
        self.tts.cancel();
        if let Some(w) = self.worker.as_mut() {
            w.notify_op("barge_in");
        }
        let next_item = ItemId::new(format!("item_barge_{}", self.turn_counter + 1));
        self.state
            .on_vad_speech_started(next_item, Millis::zero())
            .ok()
            .flatten()
            .map(|(_, played)| played)
            .unwrap_or(0)
    }

    fn reset(&mut self) {
        self.vad.reset();
        self.llm.reset();
        self.tts.reset();
        if let Some(w) = self.worker.as_mut() {
            w.notify_op("reset");
        }
        let _ = self.state.resp_retire();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use libretrans_core::audio::synth_speech_like_16k;

    #[test]
    fn default_stack_is_enabled_and_translates_turn() {
        let mut stack = DefaultStack::from_env();
        assert!(stack.is_enabled());
        assert!(stack.capabilities().enabled_by_default);

        let mut req = TranslationRequest::new("en", "es", synth_speech_like_16k(1200, 0.5));
        req.transcript_hint = Some("Hello, how are you today?".to_string());
        let out = stack.translate_turn(&req).unwrap();
        assert!(!out.bailed_backchannel);
        assert!(out.translated_text.contains("[en:es]"));
        assert!(!out.audio_24k.is_empty());
        assert!(out.eou_probability > 0.5);
    }

    #[test]
    fn default_stack_suppresses_short_backchannel() {
        let mut stack = DefaultStack::from_env();
        let mut req = TranslationRequest::new("en", "es", synth_speech_like_16k(300, 0.4));
        req.transcript_hint = Some("uh huh".to_string());
        let out = stack.translate_turn(&req).unwrap();
        assert!(out.bailed_backchannel);
        assert!(out.audio_24k.is_empty());
    }
}
