pub mod defaults;
pub mod litert;
pub mod sensevoice;
pub mod stack;
pub mod translategemma;
pub mod voice_clone;

pub use defaults::{OPT_IN_ENV, STACK_ID};
pub use litert::{AHardwareBufferDescriptor, AotCompiledModel, DimensityTier, LiteRtBackend};
pub use sensevoice::{
    strip_sensevoice_tags, LocalVadAecGate, SenseVoiceAsr, SenseVoiceBackendKind,
    SenseVoiceMetadata, SenseVoiceResult, VadAecSegment,
};
pub use stack::{
    is_enabled_in_env, BluetoothAudioController, BluetoothRoutePlan, LiteRtGemmaConfig,
    LiteRtGemmaStack,
};
pub use translategemma::{
    format_gemma3_translation_prompt, is_supported_language, language_display_name,
    supported_language_codes, TranslateGemmaEngine, TranslateGemmaOutput,
};
pub use voice_clone::{
    enroll_timbre_profile, SynthesisOutput, VoiceCloneTts, VoiceTimbreProfile,
};

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::f32::consts::PI;

    use libretrans_core::audio::{
        synth_speech_like_16k, BluetoothAudioProfile, BluetoothRoutingPolicy,
    };
    use libretrans_core::pipeline::{
        AcceleratorTarget, PipelineError, QuantizationProfile, StackKind, ThermalStatus,
        TranslationRequest, TranslationStack,
    };
    use libretrans_core::state::{RespPhase, VadPhase};
    use libretrans_core::types::{LangCode, MonoF32At16k};

    use super::*;

    fn enabled_cfg() -> LiteRtGemmaConfig {
        LiteRtGemmaConfig {
            enabled: true,
            ..LiteRtGemmaConfig::default()
        }
    }

    fn synth_voiced_16k(freq_hz: f32, duration_ms: u32, amplitude: f32) -> MonoF32At16k {
        let n = (MonoF32At16k::SAMPLE_RATE as u64 * duration_ms as u64 / 1000) as usize;
        let sr = MonoF32At16k::SAMPLE_RATE as f32;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f32 / sr;
            let sig = 0.65 * (2.0 * PI * freq_hz * t).sin()
                + 0.25 * (2.0 * PI * 2.0 * freq_hz * t).sin()
                + 0.10 * (2.0 * PI * 3.0 * freq_hz * t).sin();
            out.push((sig * amplitude).clamp(-1.0, 1.0));
        }
        MonoF32At16k::new(out)
    }

    #[test]
    fn disabled_by_default_rejects_construction() {
        let cfg = LiteRtGemmaConfig::default();
        assert!(!cfg.enabled);

        let err = LiteRtGemmaStack::new(cfg).err().expect("must fail when disabled");
        assert_eq!(
            err,
            PipelineError::Disabled {
                stack: STACK_ID,
                env_var: OPT_IN_ENV,
            }
        );

        let caps = LiteRtGemmaStack::capabilities_descriptor();
        assert_eq!(caps.kind, StackKind::AltLiteRtGemma);
        assert!(!caps.enabled_by_default);
        assert_eq!(caps.accelerator, AcceleratorTarget::MediaTekNeuroPilot);
        assert_eq!(caps.quantization, QuantizationProfile::MixedInt4Int8);
        assert!(caps.streaming_stt);
        assert!(caps.supports_voice_cloning);
        assert_eq!(caps.estimated_ram_mb, 2450);
        assert_eq!(caps.estimated_first_audio_ms, 890);
        assert!((caps.estimated_power_watts - 1.5).abs() < 1e-6);
    }

    #[test]
    fn nnapi_avoidance_and_neuropilot_aot_descriptor() {
        for forbidden in ["nnapi", "NNAPI", "android_nnapi", "nnapi_delegate"] {
            let err = LiteRtBackend::parse(forbidden).unwrap_err();
            assert!(matches!(err, PipelineError::InvalidConfig(_)));
        }

        let stack = LiteRtGemmaStack::new(enabled_cfg()).unwrap();
        let asr_aot = stack.asr_aot_model();
        let llm_aot = stack.translator_aot_model();

        assert!(!asr_aot.uses_nnapi);
        assert!(!llm_aot.uses_nnapi);
        assert!(asr_aot.verify_no_nnapi().is_ok());
        assert!(llm_aot.verify_no_nnapi().is_ok());
        assert_eq!(asr_aot.backend, LiteRtBackend::MediaTekNeuroPilot);
        assert_eq!(llm_aot.dimensity_tier, Some(DimensityTier::Dimensity9400));
        assert!(llm_aot.aot_artifact_path.contains("mt6991"));
        assert!(llm_aot.is_zero_copy_ready());
        assert!(asr_aot.is_zero_copy_ready());
        assert_eq!(
            llm_aot.active_backend_for_thermal(ThermalStatus::Nominal),
            LiteRtBackend::MediaTekNeuroPilot
        );
        assert_eq!(
            llm_aot.active_backend_for_thermal(ThermalStatus::Critical),
            LiteRtBackend::CpuXnnpack
        );
        assert!(llm_aot
            .fallback_chain
            .iter()
            .all(|b| !b.uses_deprecated_nnapi()));
    }

    #[test]
    fn sensevoice_strips_emotion_event_and_language_tags() {
        let raw = "<|en|><|HAPPY|><|Speech|><|woitn|>Good morning, welcome to Taipei!<|Applause|>";
        let (clean, meta) = strip_sensevoice_tags(raw);
        assert_eq!(clean, "Good morning, welcome to Taipei!");
        assert_eq!(meta.detected_lang.as_deref(), Some("en"));
        assert_eq!(meta.emotion.as_deref(), Some("HAPPY"));
        assert_eq!(meta.event.as_deref(), Some("Applause"));
        assert_eq!(meta.stripped_tags.len(), 5);

        let mut stack = LiteRtGemmaStack::new(enabled_cfg()).unwrap();
        let mut req = TranslationRequest::new("en", "zh", synth_speech_like_16k(1200, 0.5));
        req.transcript_hint = Some("<|en|><|NEUTRAL|><|Speech|>Please reserve a table for two.".to_string());
        let out = stack.translate_turn(&req).unwrap();
        assert_eq!(out.source_transcript, "Please reserve a table for two.");
        assert!(!out.source_transcript.contains("<|"));
        assert!(!out.bailed_backchannel);
    }

    #[test]
    fn translategemma_55_language_validation_and_unsupported_error() {
        let langs = supported_language_codes();
        assert_eq!(langs.len(), 55);
        let unique: HashSet<&str> = langs.iter().map(|(code, _)| *code).collect();
        assert_eq!(unique.len(), 55);

        assert!(is_supported_language(&LangCode::new("en")));
        assert!(is_supported_language(&LangCode::new("zh-CN")));
        assert!(is_supported_language(&LangCode::new("ja")));
        assert!(is_supported_language(&LangCode::new("cy")));
        assert!(!is_supported_language(&LangCode::new("tlh")));

        let prompt = format_gemma3_translation_prompt(
            &LangCode::new("en"),
            &LangCode::new("es"),
            "Where is the train station?",
        );
        assert!(prompt.contains("<start_of_turn>user"));
        assert!(prompt.contains("English (en) to Spanish (es)"));
        assert!(prompt.ends_with("<start_of_turn>model\n"));

        let mut stack = LiteRtGemmaStack::new(enabled_cfg()).unwrap();
        let mut req = TranslationRequest::new("en", "tlh", synth_speech_like_16k(1200, 0.5));
        req.transcript_hint = Some("Hello there.".to_string());
        let err = stack.translate_turn(&req).unwrap_err();
        assert_eq!(
            err,
            PipelineError::UnsupportedLanguagePair {
                source: "en".to_string(),
                target: "tlh".to_string(),
            }
        );
    }

    #[test]
    fn timbre_profile_enrollment_and_voice_cloned_synthesis() {
        let mut stack = LiteRtGemmaStack::new(enabled_cfg()).unwrap();

        let short_clip = synth_voiced_16k(150.0, 200, 0.5);
        assert!(matches!(
            stack.enroll_voice_profile("too_short", &short_clip),
            Err(PipelineError::AudioTooShort { .. })
        ));

        let low_voice = synth_voiced_16k(125.0, 900, 0.6);
        let high_voice = synth_voiced_16k(270.0, 900, 0.6);

        let p_low = stack.enroll_voice_profile("speaker_low", &low_voice).unwrap();
        let p_high = stack
            .enroll_voice_profile("speaker_high", &high_voice)
            .unwrap();

        assert!(p_low.pitch_hz < 160.0);
        assert!(p_high.pitch_hz > 220.0);
        assert!(p_high.spectral_centroid_hz > p_low.spectral_centroid_hz);

        let mut req_low = TranslationRequest::new("en", "fr", synth_speech_like_16k(1100, 0.5));
        req_low.transcript_hint = Some("Good evening, how are you doing?".to_string());
        req_low.voice = Some("speaker_low".to_string());
        let out_low = stack.translate_turn(&req_low).unwrap();
        assert!(stack.last_timbre_applied());
        assert!(!out_low.audio_24k.is_empty());

        let mut req_high = TranslationRequest::new("en", "fr", synth_speech_like_16k(1100, 0.5));
        req_high.transcript_hint = Some("Good evening, how are you doing?".to_string());
        req_high.voice = Some("speaker_high".to_string());
        let out_high = stack.translate_turn(&req_high).unwrap();
        assert!(stack.last_timbre_applied());
        assert_ne!(out_low.audio_24k.samples(), out_high.audio_24k.samples());
    }

    #[test]
    fn bluetooth_le_audio_and_nearby_relay_negotiation() {
        let mut stack = LiteRtGemmaStack::new(enabled_cfg()).unwrap();

        let mut req_le = TranslationRequest::new("en", "de", synth_speech_like_16k(1200, 0.5));
        req_le.transcript_hint = Some("Connecting over LE Audio now.".to_string());
        req_le.bt_policy = BluetoothRoutingPolicy {
            preferred: BluetoothAudioProfile::LeAudioIsochronousLc3,
            allow_sco_fallback: false,
            enable_aec: true,
            duck_ambient_on_tts: true,
        };
        req_le.peer_supports_le_audio = true;
        let out_le = stack.translate_turn(&req_le).unwrap();
        assert_eq!(out_le.negotiated_bt, BluetoothAudioProfile::LeAudioIsochronousLc3);
        let plan_le = stack.last_bluetooth_route().unwrap();
        assert_eq!(plan_le.codec, "LC3-ISO");
        assert!(plan_le.wideband_preserved);

        req_le.peer_supports_le_audio = false;
        let out_fallback = stack.translate_turn(&req_le).unwrap();
        assert_eq!(
            out_fallback.negotiated_bt,
            BluetoothAudioProfile::AsymmetricPhoneMicA2dpOut
        );

        let mut req_relay = TranslationRequest::new("en", "de", synth_speech_like_16k(1200, 0.5));
        req_relay.transcript_hint = Some("Nearby phone relay is active.".to_string());
        req_relay.bt_policy = BluetoothRoutingPolicy {
            preferred: BluetoothAudioProfile::DualPhoneBleRelay,
            allow_sco_fallback: false,
            enable_aec: true,
            duck_ambient_on_tts: true,
        };
        req_relay.has_nearby_peer = true;
        let out_relay = stack.translate_turn(&req_relay).unwrap();
        assert_eq!(out_relay.negotiated_bt, BluetoothAudioProfile::DualPhoneBleRelay);
        assert_eq!(stack.last_bluetooth_route().unwrap().codec, "Nearby-BLE-LC3");
    }

    #[test]
    fn barge_in_interrupts_streaming_playback_and_cancels_tts() {
        let mut stack = LiteRtGemmaStack::new(enabled_cfg()).unwrap();
        let mut req = TranslationRequest::new("en", "es", synth_speech_like_16k(1300, 0.5));
        req.transcript_hint =
            Some("This is a complete sentence that starts streaming audio.".to_string());
        let out = stack.translate_turn(&req).unwrap();
        assert!(!out.audio_24k.is_empty());
        assert!(matches!(stack.session_state().resp, RespPhase::Streaming { .. }));

        let played_ms = stack.interrupt_barge_in();
        assert_eq!(played_ms, out.audio_24k.duration_ms().raw());
        assert!(played_ms > 0);
        assert!(matches!(stack.session_state().resp, RespPhase::None));
        assert!(matches!(stack.session_state().vad, VadPhase::Speaking { .. }));
        assert!(stack.session_state().check_invariants().is_ok());

        let mut tts = VoiceCloneTts::new(true);
        tts.cancel();
        let cancelled = tts.synthesize_clauses(&["Hello world.".to_string()], None);
        assert!(cancelled.cancelled_early);
        assert!(cancelled.audio_24k.is_empty());
    }

    #[test]
    fn thermal_critical_triggers_fallback_and_throttling() {
        let mut stack = LiteRtGemmaStack::new(enabled_cfg()).unwrap();
        let mut req = TranslationRequest::new("en", "ja", synth_speech_like_16k(1200, 0.5));
        req.transcript_hint = Some("Thermal protection should keep latency bounded.".to_string());
        req.thermal = ThermalStatus::Critical;
        let out = stack.translate_turn(&req).unwrap();
        assert!(out.metrics.thermal_throttled);
        assert!(!out.bailed_backchannel);

        let mut engine = TranslateGemmaEngine::new(
            LiteRtBackend::MediaTekNeuroPilot,
            DimensityTier::Dimensity9300,
            defaults::litert::DEFAULT_AOT_CACHE_DIR,
        )
        .unwrap();
        let res = engine
            .translate_streaming(
                "Thermal protection should keep latency bounded.",
                &LangCode::new("en"),
                &LangCode::new("ja"),
                ThermalStatus::Critical,
            )
            .unwrap();
        assert!(res.thermal_throttled);
        assert!(res.thermal_fallback_engaged);
        assert_eq!(res.active_backend, LiteRtBackend::CpuXnnpack);
    }

    #[test]
    fn eou_gated_fusion_suppresses_short_backchannel() {
        let mut stack = LiteRtGemmaStack::new(enabled_cfg()).unwrap();
        let mut req = TranslationRequest::new("en", "es", synth_speech_like_16k(300, 0.4));
        req.transcript_hint = Some("<|en|><|NEUTRAL|><|Speech|>uh huh".to_string());
        let out = stack.translate_turn(&req).unwrap();
        assert!(out.bailed_backchannel);
        assert!(out.audio_24k.is_empty());
        assert_eq!(out.source_transcript, "uh huh");
    }
}
