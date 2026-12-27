use libretrans::core::audio::synth_speech_like_16k;
use libretrans::core::pipeline::{PipelineError, StackKind, TranslationRequest};
use libretrans::StackRegistry;

const ALL_ALT_KINDS: [StackKind; 5] = [
    StackKind::AltSherpaQnn,
    StackKind::AltHyMtLlamaCpp,
    StackKind::AltLiteRtGemma,
    StackKind::AltHibikiS2s,
    StackKind::AltSme2ExecuTorch,
];

#[test]
fn registry_lists_default_enabled_and_all_five_alts_disabled_by_default() {
    let entries = StackRegistry::list();
    assert_eq!(entries.len(), 6);

    let default_entry = &entries[0];
    assert_eq!(
        default_entry.kind,
        StackKind::DefaultSileroCohereEouLlmQwen3Tts
    );
    assert!(default_entry.compiled_in);
    assert!(default_entry.enabled_by_default);
    assert!(default_entry.enabled_in_env);

    for entry in &entries[1..] {
        assert!(!entry.enabled_by_default);
        assert!(entry.opt_in_env.is_some());
        assert!(entry.cargo_feature.is_some());
    }
}

#[test]
fn default_stack_works_out_of_the_box() {
    let mut stack = StackRegistry::build(StackKind::DefaultSileroCohereEouLlmQwen3Tts, false)
        .expect("default stack must build without opt-in");
    assert!(stack.is_enabled());

    let mut req = TranslationRequest::new("en", "es", synth_speech_like_16k(1200, 0.5));
    req.transcript_hint = Some("Hello, where is the exit?".to_string());
    let out = stack.translate_turn(&req).unwrap();
    assert!(!out.bailed_backchannel);
    assert!(out.translated_text.contains("[en:es]"));
    assert!(!out.audio_24k.is_empty());
}

#[test]
fn all_five_alternatives_fail_without_opt_in() {
    for kind in ALL_ALT_KINDS {
        let res = StackRegistry::build(kind, false);
        assert!(
            matches!(res, Err(PipelineError::Disabled { .. })),
            "expected {kind:?} to be disabled by default"
        );
    }
}

#[cfg(not(feature = "all-alternatives"))]
#[test]
fn default_build_does_not_compile_in_alternatives() {
    let entries = StackRegistry::list();
    for entry in &entries[1..] {
        if entry.cargo_feature == Some("alt-sherpa-qnn") && cfg!(feature = "alt-sherpa-qnn") {
            continue;
        }
        if entry.cargo_feature == Some("alt-hymt-llamacpp") && cfg!(feature = "alt-hymt-llamacpp") {
            continue;
        }
        if entry.cargo_feature == Some("alt-litert-gemma") && cfg!(feature = "alt-litert-gemma") {
            continue;
        }
        if entry.cargo_feature == Some("alt-hibiki-s2s") && cfg!(feature = "alt-hibiki-s2s") {
            continue;
        }
        if entry.cargo_feature == Some("alt-sme2-executorch")
            && cfg!(feature = "alt-sme2-executorch")
        {
            continue;
        }
        assert!(!entry.compiled_in);
    }
}

#[cfg(feature = "all-alternatives")]
#[test]
fn all_five_alternatives_run_end_to_end_when_explicitly_enabled() {
    use libretrans::core::audio::{BluetoothAudioProfile, BluetoothRoutingPolicy};
    use libretrans::core::pipeline::ThermalStatus;
    for kind in ALL_ALT_KINDS {
        let mut stack = StackRegistry::build(kind, true)
            .unwrap_or_else(|e| panic!("failed to opt into {kind:?}: {e}"));
        assert!(stack.is_enabled());
        let caps = stack.capabilities();
        assert!(!caps.enabled_by_default);
        assert!(caps.supports_barge_in);

        let mut req = TranslationRequest::new("en", "es", synth_speech_like_16k(1200, 0.5));
        req.transcript_hint =
            Some("Good evening everyone, we will start the translation now.".to_string());
        req.bt_policy = BluetoothRoutingPolicy {
            preferred: BluetoothAudioProfile::LeAudioIsochronousLc3,
            ..BluetoothRoutingPolicy::default()
        };
        req.peer_supports_le_audio = true;

        let out = stack
            .translate_turn(&req)
            .unwrap_or_else(|e| panic!("turn failed for {kind:?}: {e}"));
        assert_eq!(out.stack, kind);
        assert!(!out.bailed_backchannel);
        assert!(!out.audio_24k.is_empty());
        assert!(out.metrics.first_audio_ms > 0);

        let mut hot = req.clone();
        hot.thermal = ThermalStatus::Critical;
        let out_hot = stack.translate_turn(&hot).unwrap();
        assert!(out_hot.metrics.thermal_throttled);

        let _ = stack.interrupt_barge_in();
        stack.reset();
    }
}
