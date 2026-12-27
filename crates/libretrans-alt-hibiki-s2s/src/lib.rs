pub mod codec;
pub mod defaults;
pub mod multistream;
pub mod stack;

pub use codec::{Fp16PrecisionGuard, MimiRvqCodec, PitchTracker, RvqFrame, RvqRingBuffer, RvqRingEntry};
pub use defaults::{OPT_IN_ENV, STACK_ID};
pub use multistream::{
    clamp_cfg_scale, validate_cfg_scale, DelayScheduler, MultistreamDecoder, MultistreamFrame,
};
pub use stack::{
    is_enabled_in_env, is_supported_language_pair, supported_language_pairs, HibikiS2sConfig,
    HibikiS2sStack, HibikiVariant,
};

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use libretrans_core::audio::{rms_energy, synth_speech_like_16k};
    use libretrans_core::defaults as core_defaults;
    use libretrans_core::pipeline::{
        AcceleratorTarget, PipelineError, QuantizationProfile, StackKind, ThermalStatus,
        TranslationRequest, TranslationStack,
    };
    use libretrans_core::state::{RespPhase, VadPhase};
    use libretrans_core::types::MonoF32At16k;

    use super::*;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn enabled_cfg() -> HibikiS2sConfig {
        HibikiS2sConfig {
            enabled: true,
            ..HibikiS2sConfig::default()
        }
    }

    #[test]
    fn disabled_by_default_rejects_construction() {
        let cfg = HibikiS2sConfig::default();
        assert!(!cfg.enabled);
        assert_eq!(cfg.frame_rate_hz, 12.5);
        assert_eq!(cfg.rvq_codebooks, 8);
        assert_eq!(cfg.cfg_scale, 1.5);
        assert_eq!(cfg.delay_frames, 10);
        assert_eq!(cfg.model_variant, HibikiVariant::Hibiki1BMobile);

        let err = HibikiS2sStack::new(cfg).err().expect("must fail when disabled");
        assert_eq!(
            err,
            PipelineError::Disabled {
                stack: STACK_ID,
                env_var: OPT_IN_ENV,
            }
        );

        let caps = HibikiS2sStack::capabilities_descriptor();
        assert_eq!(caps.kind, StackKind::AltHibikiS2s);
        assert!(!caps.enabled_by_default);
        assert_eq!(caps.accelerator, AcceleratorTarget::AppleNeuralEngine);
        assert_eq!(caps.quantization, QuantizationProfile::Int8BackboneFp16Rvq);
        assert!(caps.streaming_stt);
        assert!(caps.unified_speech_to_speech);
        assert!(caps.supports_voice_cloning);
        assert!(caps.supports_barge_in);
        assert_eq!(caps.estimated_ram_mb, 1650);
        assert_eq!(caps.estimated_first_audio_ms, 560);
        assert!((caps.estimated_power_watts - 1.3).abs() < 1e-5);
    }

    #[test]
    fn env_opt_in_enables_via_flag_or_stack_selector() {
        let _guard = ENV_LOCK.lock().unwrap();
        std::env::remove_var(OPT_IN_ENV);
        std::env::remove_var(core_defaults::env::LIBRETRANS_STACK);
        assert!(!is_enabled_in_env());
        assert!(matches!(
            HibikiS2sStack::from_env(),
            Err(PipelineError::Disabled {
                stack: STACK_ID,
                env_var: OPT_IN_ENV
            })
        ));

        std::env::set_var(OPT_IN_ENV, "1");
        assert!(is_enabled_in_env());
        let stack = HibikiS2sStack::from_env().expect("enabled via opt-in env");
        assert!(stack.is_enabled());
        std::env::remove_var(OPT_IN_ENV);

        std::env::set_var(core_defaults::env::LIBRETRANS_STACK, "alt-hibiki-s2s");
        assert!(is_enabled_in_env());
        let stack2 = HibikiS2sStack::from_env().expect("enabled via LIBRETRANS_STACK");
        assert_eq!(stack2.kind(), StackKind::AltHibikiS2s);
        std::env::remove_var(core_defaults::env::LIBRETRANS_STACK);
    }

    #[test]
    fn framing_math_12_5hz_1280_in_to_1920_out() {
        let mut codec = MimiRvqCodec::new(defaults::DEFAULT_FRAME_RATE_HZ, defaults::DEFAULT_RVQ_CODEBOOKS);
        assert_eq!(codec.in_samples_per_frame(), 1280);
        assert_eq!(codec.out_samples_per_frame(), 1920);

        let speech = synth_speech_like_16k(800, 0.45);
        assert_eq!(speech.len(), 12_800);
        let frames = codec.encode_stream(&speech);
        assert_eq!(frames.len(), 10);
        for f in &frames {
            assert_eq!(f.tokens.len(), defaults::DEFAULT_RVQ_CODEBOOKS);
        }

        let token_vecs: Vec<Vec<u16>> = frames.iter().map(|f| f.tokens.clone()).collect();
        let pitches: Vec<f32> = frames.iter().map(|f| f.pitch_hz).collect();
        let decoded = codec.decode_stream(&token_vecs, 0.5, &pitches);
        assert_eq!(decoded.len(), 10 * 1920);
        assert_eq!(decoded.duration_ms().raw(), 800);
    }

    #[test]
    fn rvq_round_trip_preserves_energy_and_tracks_pitch() {
        let mut codec = MimiRvqCodec::new(defaults::DEFAULT_FRAME_RATE_HZ, defaults::DEFAULT_RVQ_CODEBOOKS);
        let speech = synth_speech_like_16k(400, 0.4);
        let in_rms = rms_energy(speech.samples());

        let frames = codec.encode_stream(&speech);
        assert_eq!(frames.len(), 5);
        let mean_pitch: f32 =
            frames.iter().map(|f| f.pitch_hz).sum::<f32>() / frames.len() as f32;
        assert!(
            (mean_pitch - 220.0).abs() < 25.0,
            "expected pitch near 220 Hz, got {mean_pitch}"
        );

        let token_vecs: Vec<Vec<u16>> = frames.iter().map(|f| f.tokens.clone()).collect();
        let pitches: Vec<f32> = frames.iter().map(|f| f.pitch_hz).collect();
        let decoded = codec.decode_stream(&token_vecs, 0.75, &pitches);
        let out_rms = rms_energy(decoded.samples());

        let rel_err = (out_rms - in_rms).abs() / in_rms.max(1e-6);
        assert!(
            rel_err < 0.15,
            "round-trip RMS diverged: in={in_rms}, out={out_rms}, rel_err={rel_err}"
        );
    }

    #[test]
    fn fp16_guardrail_clamps_overflow_and_flushes_subnormals() {
        let mut guard = Fp16PrecisionGuard::new();
        assert_eq!(guard.quantize(100_000.0), defaults::FP16_MAX_ABS);
        assert_eq!(guard.clamped_overflows, 1);

        assert_eq!(guard.quantize(1e-7), 0.0);
        assert_eq!(guard.flushed_subnormals, 1);

        assert_eq!(guard.quantize(f32::NAN), 0.0);
        assert_eq!(guard.quantize(f32::INFINITY), 0.0);
        assert_eq!(guard.sanitized_non_finite, 2);

        let q = guard.quantize(0.5);
        assert!((q - 0.5).abs() < 1e-6);
    }

    #[test]
    fn cfg_scale_validation_and_clamping() {
        assert_eq!(clamp_cfg_scale(0.2), 1.0);
        assert_eq!(clamp_cfg_scale(1.8), 1.8);
        assert_eq!(clamp_cfg_scale(9.5), 3.0);
        assert_eq!(clamp_cfg_scale(f32::NAN), defaults::DEFAULT_CFG_SCALE);

        assert!(validate_cfg_scale(1.0).is_ok());
        assert!(validate_cfg_scale(3.0).is_ok());
        assert!(matches!(validate_cfg_scale(0.99), Err(PipelineError::InvalidConfig(_))));
        assert!(matches!(validate_cfg_scale(3.01), Err(PipelineError::InvalidConfig(_))));
        assert!(matches!(validate_cfg_scale(f32::NAN), Err(PipelineError::InvalidConfig(_))));

        let mut stack = HibikiS2sStack::new(enabled_cfg()).unwrap();
        assert!(stack.set_cfg_scale(2.4).is_ok());
        assert_eq!(stack.config().cfg_scale, 2.4);
        assert!(matches!(
            stack.set_cfg_scale(4.0),
            Err(PipelineError::InvalidConfig(_))
        ));
        assert_eq!(stack.config().cfg_scale, 2.4);

        let mut dec = MultistreamDecoder::new(8, 1.0, 4);
        let low_prosody = dec.prosody_preservation_weight();
        let low_ling = dec.linguistic_guidance_weight();
        assert_eq!(dec.set_cfg_scale_clamped(5.0), 3.0);
        let high_prosody = dec.prosody_preservation_weight();
        let high_ling = dec.linguistic_guidance_weight();
        assert!(low_prosody > high_prosody);
        assert!(high_ling > low_ling);
    }

    #[test]
    fn unsupported_language_pair_rejected() {
        assert!(is_supported_language_pair("en", "fr"));
        assert!(is_supported_language_pair("ja", "en"));
        assert!(!is_supported_language_pair("fr", "ja"));
        assert!(!is_supported_language_pair("en", "en"));
        assert!(!is_supported_language_pair("zh", "ko"));
        assert_eq!(supported_language_pairs().len(), 12);

        let mut stack = HibikiS2sStack::new(enabled_cfg()).unwrap();
        let req = TranslationRequest::new("fr", "ja", synth_speech_like_16k(800, 0.4));
        let err = stack.translate_turn(&req).err().expect("must reject unsupported pair");
        assert_eq!(
            err,
            PipelineError::UnsupportedLanguagePair {
                source: "fr".to_string(),
                target: "ja".to_string(),
            }
        );
    }

    #[test]
    fn simultaneous_turn_translation_produces_24k_audio_and_clauses() {
        let mut stack = HibikiS2sStack::new(enabled_cfg()).unwrap();
        let mut req = TranslationRequest::new("en", "fr", synth_speech_like_16k(1200, 0.45));
        req.transcript_hint =
            Some("Good morning everyone, welcome to the simultaneous demo.".to_string());

        let out = stack.translate_turn(&req).unwrap();
        assert_eq!(out.stack, StackKind::AltHibikiS2s);
        assert!(!out.bailed_backchannel);
        assert!(out.translated_text.contains("[en:fr]"));
        assert!(!out.emitted_clauses.is_empty());
        assert!(!out.audio_24k.is_empty());
        assert!(rms_energy(out.audio_24k.samples()) > 0.05);
        assert_eq!(out.committed_delay_ms.raw(), 800);
        assert_eq!(out.metrics.peak_ram_mb, 1650);
        assert!(!out.metrics.thermal_throttled);
        assert!(matches!(stack.session_state().resp, RespPhase::None));
    }

    #[test]
    fn thermal_delay_widening_increases_effective_delay_frames() {
        let mut scheduler = DelayScheduler::new(10);
        assert_eq!(scheduler.update_thermal(ThermalStatus::Nominal), 10);
        assert_eq!(scheduler.update_thermal(ThermalStatus::Fair), 12);
        assert_eq!(scheduler.update_thermal(ThermalStatus::Serious), 14);
        assert_eq!(scheduler.update_thermal(ThermalStatus::Critical), 18);

        let mut stack = HibikiS2sStack::new(enabled_cfg()).unwrap();
        let mut nominal_req = TranslationRequest::new("en", "de", synth_speech_like_16k(1040, 0.4));
        nominal_req.transcript_hint = Some("Testing nominal thermal delay.".to_string());
        nominal_req.thermal = ThermalStatus::Nominal;
        let out_nom = stack.translate_turn(&nominal_req).unwrap();
        let nom_delay = stack.effective_delay_frames();

        let mut serious_req = nominal_req.clone();
        serious_req.thermal = ThermalStatus::Serious;
        let out_ser = stack.translate_turn(&serious_req).unwrap();
        let ser_delay = stack.effective_delay_frames();

        let mut critical_req = nominal_req;
        critical_req.thermal = ThermalStatus::Critical;
        let out_crit = stack.translate_turn(&critical_req).unwrap();
        let crit_delay = stack.effective_delay_frames();

        assert!(ser_delay > nom_delay);
        assert!(crit_delay > ser_delay);
        assert!(out_ser.committed_delay_ms > out_nom.committed_delay_ms);
        assert!(out_crit.committed_delay_ms > out_ser.committed_delay_ms);
        assert!(!out_nom.metrics.thermal_throttled);
        assert!(out_ser.metrics.thermal_throttled);
        assert!(out_crit.metrics.thermal_throttled);
    }

    #[test]
    fn barge_in_flushes_rvq_ring_immediately_and_preserves_invariants() {
        let cfg = HibikiS2sConfig {
            enabled: true,
            delay_frames: 2,
            ..HibikiS2sConfig::default()
        };
        let mut stack = HibikiS2sStack::new(cfg).unwrap();
        stack
            .begin_streaming_turn("en", "es", ThermalStatus::Nominal)
            .unwrap();

        let speech = synth_speech_like_16k(480, 0.5);
        for (i, chunk) in speech.samples().chunks(defaults::IN_SAMPLES_PER_FRAME).enumerate() {
            let tok = if i >= 2 { Some(format!("word_{i}")) } else { None };
            let _ = stack.push_input_frame(chunk, tok).unwrap();
        }
        assert_eq!(stack.pending_rvq_frames(), 4);

        let first_audio = stack.pop_output_frame_24k().expect("first 80ms frame");
        assert_eq!(first_audio.len(), defaults::OUT_SAMPLES_PER_FRAME);
        assert_eq!(first_audio.duration_ms().raw(), 80);
        assert_eq!(stack.pending_rvq_frames(), 3);

        let played_ms = stack.interrupt_barge_in();
        assert_eq!(played_ms, 80);
        assert_eq!(stack.pending_rvq_frames(), 0);
        assert_eq!(stack.last_flushed_frames(), 3);
        assert!(matches!(stack.session_state().vad, VadPhase::Speaking { .. }));
        assert!(matches!(stack.session_state().resp, RespPhase::None));
        assert!(stack.session_state().check_invariants().is_ok());

        let follow_up = TranslationRequest::new("en", "es", synth_speech_like_16k(960, 0.45));
        let out = stack.translate_turn(&follow_up).unwrap();
        assert!(!out.audio_24k.is_empty());
    }

    #[test]
    fn silent_and_short_audio_handled_cleanly() {
        let mut stack = HibikiS2sStack::new(enabled_cfg()).unwrap();

        let short_req = TranslationRequest::new("en", "it", synth_speech_like_16k(40, 0.4));
        assert!(matches!(
            stack.translate_turn(&short_req),
            Err(PipelineError::AudioTooShort { ms: 40, .. })
        ));

        let silent = MonoF32At16k::new(vec![0.0_f32; 4800]);
        let silent_req = TranslationRequest::new("en", "pt", silent);
        let out = stack.translate_turn(&silent_req).unwrap();
        assert!(out.bailed_backchannel);
        assert!(out.audio_24k.is_empty());
    }
}
