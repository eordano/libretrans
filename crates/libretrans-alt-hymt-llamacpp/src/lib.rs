pub mod defaults;
pub mod hymt;
pub mod kokoro;
pub mod stack;
pub mod whisper;

pub use hymt::{
    select_gguf_profile, HexagonHtpPrefillPlan, HyMtModelSpec, HyMtQuantProfile,
    HyMtTranslationResult, HyMtTranslator, HyMtVersion, KvContextEntry, RollingKvWindow,
};
pub use kokoro::{
    clean_phonemes, default_voice_for_lang, resolve_voice_lang, split_phoneme_chunks,
    text_to_phonemes, KokoroConfig, KokoroSynthResult, KokoroTts, MAX_PHONEME_LENGTH,
};
pub use stack::{
    is_enabled_in_env, BleRelayDescriptor, HyMtLlamaCppConfig, HyMtLlamaCppStack, OPT_IN_ENV,
    STACK_ID,
};
pub use whisper::{
    EnergyVadGate, SpeechSegment, WhisperBackend, WhisperCppStt, WhisperRunnerDescriptor,
    WhisperSegment, WhisperTranscript,
};

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::Mutex;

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

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn clear_opt_in_env() {
        std::env::remove_var(OPT_IN_ENV);
        std::env::remove_var(libretrans_core::defaults::env::LIBRETRANS_STACK);
        std::env::remove_var(defaults::env::HYMT_QUANT_PROFILE);
        std::env::remove_var(defaults::env::HYMT_VERSION);
        std::env::remove_var(defaults::env::HYMT_HEXAGON_PREFILL);
        std::env::remove_var(defaults::env::KOKORO_VOICE);
    }

    #[test]
    fn disabled_by_default_and_rejects_construction() {
        let _guard = ENV_LOCK.lock().unwrap();
        clear_opt_in_env();

        assert!(!is_enabled_in_env());
        let cfg = HyMtLlamaCppConfig::default();
        assert!(!cfg.enabled);

        let err = HyMtLlamaCppStack::new(cfg).err().unwrap();
        assert_eq!(
            err,
            PipelineError::Disabled {
                stack: STACK_ID,
                env_var: OPT_IN_ENV,
            }
        );

        let env_err = HyMtLlamaCppStack::from_env().err().unwrap();
        assert_eq!(
            env_err,
            PipelineError::Disabled {
                stack: STACK_ID,
                env_var: OPT_IN_ENV,
            }
        );

        let caps = HyMtLlamaCppStack::capabilities_descriptor();
        assert_eq!(caps.kind, StackKind::AltHyMtLlamaCpp);
        assert!(!caps.enabled_by_default);
        assert_eq!(caps.accelerator, AcceleratorTarget::QualcommHexagonHtp);
        assert_eq!(caps.quantization, QuantizationProfile::Sub2BitSherry);
        assert!(!caps.streaming_stt);
        assert_eq!(caps.estimated_ram_mb, 1350);
        assert_eq!(caps.estimated_first_audio_ms, 920);
        assert!((caps.estimated_power_watts - 1.4).abs() < 1e-5);
    }

    #[test]
    fn env_opt_in_enables_via_flag_or_stack_selector() {
        let _guard = ENV_LOCK.lock().unwrap();
        clear_opt_in_env();

        std::env::set_var(OPT_IN_ENV, "1");
        assert!(is_enabled_in_env());
        let stack = HyMtLlamaCppStack::from_env().unwrap();
        assert!(stack.is_enabled());
        assert_eq!(stack.kind(), StackKind::AltHyMtLlamaCpp);

        clear_opt_in_env();
        std::env::set_var(
            libretrans_core::defaults::env::LIBRETRANS_STACK,
            "alt-hymt-llamacpp",
        );
        assert!(is_enabled_in_env());
        let stack2 = HyMtLlamaCppStack::from_env().unwrap();
        assert!(stack2.is_enabled());

        clear_opt_in_env();
    }

    #[test]
    fn sherry_125bit_vs_q4km_ram_budgets_and_hexagon_prefill() {
        let sherry = select_gguf_profile(
            HyMtVersion::HyMt2_1_8B,
            HyMtQuantProfile::Sherry125Bit,
            true,
        );
        let q4km = select_gguf_profile(HyMtVersion::HyMt2_1_8B, HyMtQuantProfile::Q4KM, true);
        let q80 = select_gguf_profile(HyMtVersion::HyMt2_1_8B, HyMtQuantProfile::Q80, true);
        let sherry_cpu = select_gguf_profile(
            HyMtVersion::HyMt2_1_8B,
            HyMtQuantProfile::Sherry125Bit,
            false,
        );

        assert_eq!(sherry.weights_ram_mb, 440);
        assert_eq!(sherry.total_stack_ram_mb, 1350);
        assert_eq!(q4km.weights_ram_mb, 1100);
        assert!(q4km.total_stack_ram_mb > sherry.total_stack_ram_mb);
        assert!(q80.weights_ram_mb > q4km.weights_ram_mb);
        assert!(sherry.prefill_tok_per_sec > sherry_cpu.prefill_tok_per_sec);
        assert!(sherry.decode_tok_per_sec > q4km.decode_tok_per_sec);

        let plan = HexagonHtpPrefillPlan::build(
            true,
            HyMtQuantProfile::Sherry125Bit,
            ThermalStatus::Nominal,
        );
        assert!(plan.enabled);
        assert!(plan.unsigned_pd);
        assert_eq!(plan.dsp_domain, "cdsp");
        let args = plan.llama_cpp_args(&sherry);
        assert!(args.contains(&"--hexagon-prefill".to_string()));
        assert!(args.contains(&"--fastrpc-unsigned-pd".to_string()));
    }

    #[test]
    fn hymt2_33_langs_vs_hymt3_102_langs_support() {
        let set2: HashSet<&str> = defaults::hymt::HYMT2_LANGS.iter().copied().collect();
        assert_eq!(set2.len(), 33);
        let mut set3 = set2.clone();
        set3.extend(defaults::hymt::HYMT3_EXTRA_LANGS.iter().copied());
        assert_eq!(set3.len(), 102);

        assert_eq!(HyMtVersion::HyMt2_1_8B.supported_language_count(), 33);
        assert_eq!(HyMtVersion::HyMt3_7B.supported_language_count(), 102);

        let en = LangCode::new("en");
        let zh_cn = LangCode::new("zh-CN");
        let sw = LangCode::new("sw");
        let unknown = LangCode::new("xx");

        assert!(HyMtVersion::HyMt2_1_8B.supports_pair(&en, &zh_cn));
        assert!(!HyMtVersion::HyMt2_1_8B.supports_pair(&en, &sw));
        assert!(HyMtVersion::HyMt3_7B.supports_pair(&en, &sw));
        assert!(!HyMtVersion::HyMt3_7B.supports_pair(&en, &unknown));

        let mut cfg = HyMtLlamaCppConfig::default();
        cfg.enabled = true;
        cfg.hy_mt_version = HyMtVersion::HyMt2_1_8B;
        let mut stack = HyMtLlamaCppStack::new(cfg).unwrap();
        let mut req = TranslationRequest::new("en", "sw", synth_speech_like_16k(1000, 0.5));
        req.transcript_hint = Some("Hello there, how are you doing today?".to_string());
        let err = stack.translate_turn(&req).unwrap_err();
        assert_eq!(
            err,
            PipelineError::UnsupportedLanguagePair {
                source: "en".to_string(),
                target: "sw".to_string(),
            }
        );
    }

    #[test]
    fn kokoro_phoneme_cleaning_voice_prefix_and_510_chunking() {
        let cleaned = clean_phonemes("  rʲ xɬ  hello   world  ");
        assert_eq!(cleaned, "ɹj kl hello woɹld");

        assert_eq!(resolve_voice_lang("af_heart"), Some("en"));
        assert_eq!(resolve_voice_lang("bf_emma"), Some("en"));
        assert_eq!(resolve_voice_lang("ef_dora"), Some("es"));
        assert_eq!(resolve_voice_lang("ff_siwis"), Some("fr"));
        assert_eq!(resolve_voice_lang("hf_alpha"), Some("hi"));
        assert_eq!(resolve_voice_lang("if_sara"), Some("it"));
        assert_eq!(resolve_voice_lang("jf_alpha"), Some("ja"));
        assert_eq!(resolve_voice_lang("pf_dora"), Some("pt"));
        assert_eq!(resolve_voice_lang("zf_xiaobei"), Some("zh"));
        assert_eq!(resolve_voice_lang("qf_unknown"), None);

        assert_eq!(MAX_PHONEME_LENGTH, 510);
        let long_sentence = "hello world from kokoro synthesizer. ".repeat(35);
        assert!(long_sentence.chars().count() > MAX_PHONEME_LENGTH);
        let chunks = split_phoneme_chunks(&clean_phonemes(&long_sentence), MAX_PHONEME_LENGTH);
        assert!(chunks.len() >= 3);
        for chunk in &chunks {
            assert!(!chunk.is_empty());
            assert!(chunk.chars().count() <= MAX_PHONEME_LENGTH);
        }

        let unspaced_ipa = "ɹ".repeat(1200);
        let hard_chunks = split_phoneme_chunks(&unspaced_ipa, MAX_PHONEME_LENGTH);
        assert_eq!(hard_chunks.len(), 3);
        assert_eq!(hard_chunks[0].chars().count(), 510);
        assert_eq!(hard_chunks[1].chars().count(), 510);
        assert_eq!(hard_chunks[2].chars().count(), 180);
    }

    #[test]
    fn full_turn_translation_kv_window_and_silence_pregate() {
        let mut cfg = HyMtLlamaCppConfig::default();
        cfg.enabled = true;
        let mut stack = HyMtLlamaCppStack::new(cfg).unwrap();

        let silent = MonoF32At16k::new(vec![0.0_f32; 16_000]);
        let req_silent = TranslationRequest::new("en", "es", silent);
        let out_silent = stack.translate_turn(&req_silent).unwrap();
        assert!(out_silent.bailed_backchannel);
        assert!(out_silent.audio_24k.is_empty());

        let mut req = TranslationRequest::new("auto", "es", synth_speech_like_16k(1200, 0.5));
        req.transcript_hint =
            Some("Good morning everyone, we are starting the translation session now.".to_string());
        let out = stack.translate_turn(&req).unwrap();
        assert!(!out.bailed_backchannel);
        assert_eq!(out.stack, StackKind::AltHyMtLlamaCpp);
        assert!(out.translated_text.starts_with("[en:es]"));
        assert!(!out.emitted_clauses.is_empty());
        assert!(!out.audio_24k.is_empty());
        assert!(out.eou_probability > 0.5);
        assert!(out.committed_delay_ms.raw() <= defaults::eou::MAX_DELAY_MS);
        assert_eq!(out.metrics.peak_ram_mb, 1350);
        assert_eq!(stack.translator().kv_window().len(), 1);
        assert!(stack.session_state().check_invariants().is_ok());

        for idx in 0..8 {
            let mut next_req =
                TranslationRequest::new("en", "es", synth_speech_like_16k(900, 0.45));
            next_req.transcript_hint = Some(format!("Turn number {idx} completes cleanly."));
            let _ = stack.translate_turn(&next_req).unwrap();
        }
        assert!(stack.translator().kv_window().len() <= defaults::hymt::KV_MAX_TURNS);
        assert!(stack.translator().kv_window().evicted_turns() > 0);
    }

    #[test]
    fn dual_phone_ble_relay_negotiation_and_a2dp_fallback() {
        let mut cfg = HyMtLlamaCppConfig::default();
        cfg.enabled = true;
        let mut stack = HyMtLlamaCppStack::new(cfg).unwrap();

        let mut req_ble = TranslationRequest::new("en", "fr", synth_speech_like_16k(1000, 0.5));
        req_ble.transcript_hint = Some("Connecting to nearby peer over BLE relay.".to_string());
        req_ble.bt_policy = BluetoothRoutingPolicy {
            preferred: BluetoothAudioProfile::DualPhoneBleRelay,
            ..BluetoothRoutingPolicy::default()
        };
        req_ble.has_nearby_peer = true;

        let out_ble = stack.translate_turn(&req_ble).unwrap();
        assert_eq!(out_ble.negotiated_bt, BluetoothAudioProfile::DualPhoneBleRelay);
        assert!(stack.ble_relay().peer_connected);
        assert!(out_ble.negotiated_bt.preserves_wideband_playback());

        let mut req_no_peer = req_ble.clone();
        req_no_peer.has_nearby_peer = false;
        let out_fallback = stack.translate_turn(&req_no_peer).unwrap();
        assert_eq!(
            out_fallback.negotiated_bt,
            BluetoothAudioProfile::AsymmetricPhoneMicA2dpOut
        );
        assert!(!stack.ble_relay().peer_connected);
    }

    #[test]
    fn thermal_scaling_auto_downgrades_q4km_to_sherry125bit() {
        let mut cfg = HyMtLlamaCppConfig::default();
        cfg.enabled = true;
        cfg.quant_profile = HyMtQuantProfile::Q4KM;
        let mut stack = HyMtLlamaCppStack::new(cfg).unwrap();

        let mut req_nom = TranslationRequest::new("en", "de", synth_speech_like_16k(1100, 0.5));
        req_nom.transcript_hint = Some("Testing nominal thermal budget right now.".to_string());
        req_nom.thermal = ThermalStatus::Nominal;
        let out_nom = stack.translate_turn(&req_nom).unwrap();
        assert_eq!(stack.active_quant_profile(), HyMtQuantProfile::Q4KM);
        assert!(!out_nom.metrics.thermal_throttled);
        let q4_ram = out_nom.metrics.peak_ram_mb;

        let mut req_serious = req_nom.clone();
        req_serious.thermal = ThermalStatus::Serious;
        let out_serious = stack.translate_turn(&req_serious).unwrap();
        assert_eq!(stack.active_quant_profile(), HyMtQuantProfile::Sherry125Bit);
        assert!(out_serious.metrics.thermal_throttled);
        assert_eq!(out_serious.metrics.peak_ram_mb, 1350);
        assert!(out_serious.metrics.peak_ram_mb < q4_ram);

        let mut req_critical = req_nom.clone();
        req_critical.thermal = ThermalStatus::Critical;
        let out_critical = stack.translate_turn(&req_critical).unwrap();
        assert_eq!(stack.active_quant_profile(), HyMtQuantProfile::Sherry125Bit);
        assert!(out_critical.metrics.thermal_throttled);
        assert_eq!(
            stack.last_prefill_plan().unwrap().prefill_chunk_tokens,
            defaults::hymt::HEXAGON_PREFILL_CHUNK_THROTTLED
        );
    }

    #[test]
    fn barge_in_cancels_kokoro_and_updates_session_state() {
        let tts = KokoroTts::new(KokoroConfig::default());
        let clauses = vec![
            "First clause plays out.".to_string(),
            "Second clause should be cancelled.".to_string(),
            "Third clause never starts.".to_string(),
        ];
        let res = tts.synthesize_clauses_with_hook(&clauses, Some("af_heart"), &LangCode::new("en"), |idx| {
            if idx == 0 {
                tts.cancel();
            }
        });
        assert!(res.cancelled_mid_stream);
        assert_eq!(res.phoneme_chunks.len(), 1);
        assert!(!res.audio_24k.is_empty());

        let mut cfg = HyMtLlamaCppConfig::default();
        cfg.enabled = true;
        let mut stack = HyMtLlamaCppStack::new(cfg).unwrap();
        let mut req = TranslationRequest::new("en", "es", synth_speech_like_16k(1100, 0.5));
        req.transcript_hint = Some("Hello friend, please tell me how the trip went.".to_string());
        let out = stack.translate_turn(&req).unwrap();
        let expected_played = out.audio_24k.duration_ms().raw();
        assert!(expected_played > 0);
        assert!(matches!(stack.session_state().resp, RespPhase::Streaming { .. }));

        let interrupted_ms = stack.interrupt_barge_in();
        assert_eq!(interrupted_ms, expected_played);
        assert!(stack.tts().is_cancelled());
        assert!(matches!(stack.session_state().resp, RespPhase::None));
        assert!(matches!(stack.session_state().vad, VadPhase::Speaking { .. }));
        assert!(stack.session_state().check_invariants().is_ok());

        stack.reset();
        assert!(!stack.tts().is_cancelled());
        assert!(stack.session_state().check_invariants().is_ok());
    }

    #[test]
    fn whisper_runner_cli_args_auto_lang_and_audio_too_short() {
        let desc = WhisperRunnerDescriptor {
            backend: WhisperBackend::Vulkan,
            ..WhisperRunnerDescriptor::default()
        };
        let args = desc.cli_args(None);
        assert!(args.contains(&"-l".to_string()));
        assert!(args.contains(&"auto".to_string()));
        assert!(args.contains(&"vulkan".to_string()));
        assert!(args.contains(&"-fa".to_string()));

        let stt = WhisperCppStt::new(desc);
        let audio = synth_speech_like_16k(1000, 0.5);
        let ja_res = stt.transcribe(&audio, &LangCode::new("auto"), Some("こんにちは。元気ですか？"));
        assert_eq!(ja_res.detected_lang.as_str(), "ja");
        assert_eq!(ja_res.segments.len(), 2);
        assert!(!ja_res.gated_silence);

        let mut cfg = HyMtLlamaCppConfig::default();
        cfg.enabled = true;
        let mut stack = HyMtLlamaCppStack::new(cfg).unwrap();
        let short_req = TranslationRequest::new("en", "es", synth_speech_like_16k(40, 0.5));
        let err = stack.translate_turn(&short_req).unwrap_err();
        assert!(matches!(err, PipelineError::AudioTooShort { .. }));
    }
}
