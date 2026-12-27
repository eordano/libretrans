# Product

<!-- impeccable:product-schema 1 -->

## Platform

android

## Stack

Kotlin + Jetpack Compose + Material Design 3 (zero Google Play Services, zero GMS, zero NNAPI) + Rust JNI native core (`libretrans-core` + `libretrans-alt-sme2-executorch` compiled for `aarch64-linux-android` and host `x86_64`) + ExecuTorch `.pte` XNNPACK / ARMv9 KleidiAI + ONNX Runtime CPU/XNNPACK + OkHttp streaming client for `speaches-plus`.

## Users

Bilingual and multilingual travelers, engineers, and privacy-focused users on GrapheneOS (Pixel 10 Pro) having real-time face-to-face, café, airport, and earbud-assisted spoken conversations in two languages.

## Product Purpose

Deliver AirPods Live Translation-class simultaneous speech-to-speech interpretation on GrapheneOS without Google Play Services or cloud lock-in, with instant switching between maximum-accuracy self-hosted Online inference (`speaches-plus`) and 100% on-device Offline inference (`alt-sme2-executorch`) without losing conversation state.

## Positioning

Combines a formally structured RFC v3 turn-taking and barge-in Rust core, Bluetooth wideband audio protection (asymmetric phone mic + stereo A2DP/LE Audio LC3 without HFP/SCO degradation), audio-locked word-by-word highlighting synced to `AudioTrack.playbackHeadPosition`, and dual Online/Offline engines with transparent speed-to-quality presets and expert knobs.

## Operating Context

- Used in dimly lit cafés, airports, streets, and across tables — both hands-free in a pocket with Bluetooth earbuds and placed flat on a table in 180° Face-to-Face split mode.
- Must survive screen-off pocket operation via Android Foreground Service (`microphone|mediaPlayback`), respect thermal pressure (`PowerManager.THERMAL_STATUS_*`), and handle quiet far-field mic input via post-VAD speech-only AGC normalization.

## Capabilities and Constraints

- Target hardware: GrapheneOS on Pixel 10 Pro (Android 15/16, 16 GB RAM, ARMv9 CPU).
- Zero Google Play Services (zero GMS), zero AICore, zero deprecated NNAPI.
- Online mode (`default` stack): connects to configurable `speaches-plus` (`Silero VAD + Cohere Transcribe 2 + Gated Fusion EOU + Streaming LLM with enable_thinking=false + Qwen3-TTS 12Hz streaming PCM` or `/v1/realtime` WebSocket) with automatic Offline fallback.
- Offline mode (`alt-sme2-executorch` stack): 100% on-device Airplane Mode operation using Rust JNI + ExecuTorch `.pte` XNNPACK/KleidiAI + ONNX Runtime (`Silero VAD`, `Smart-Turn v3`, `Moonshine`/`Zipformer`, `MarianMT`/`NLLB`, `Piper VITS`).
- Speed/Quality presets (`Ultra-Fast`, `Balanced`, `Max Accuracy`) plus expandable granular tuning knobs and zero-GMS offline model pack manager (URL or `/sdcard/Download` import + SHA-256 verification).

## Brand Commitments

- Name: `libretrans`
- Pinned aesthetic direction: Deep obsidian/slate OLED acoustic instrument theme, luminous live acoustic aura/waveform ring morphing smoothly across states (`Listening` cyan/teal -> `Translating` warm amber -> `Speaking` emerald -> `Barge-in` crisp flash), calm glanceable typography, thumb-ergonomic bottom control dock, and audio-locked word-by-word highlighting.

## Evidence on Hand

- Verified Rust workspace (`crates/libretrans-core`, `crates/libretrans-default`, `crates/libretrans-alt-sme2-executorch`, `crates/libretrans-android-jni`, `crates/libretrans-ios-ffi`, etc.) with unit and integration tests.
- Configurable `speaches-plus` online backend and on-device ExecuTorch `.pte` + ONNX models in `models/`.

## Product Principles

1. **Voice-first, glanceable calm:** The conversation and acoustic presence lead; controls live inside natural thumb reach without visual clutter.
2. **Never degrade audio or lose a turn:** Protect stereo wideband Bluetooth output from HFP/SCO downgrade, support instant millisecond-exact barge-in, and switch Online/Offline seamlessly without dropping transcript history.
3. **Honest speed-to-quality control:** One-tap presets make the latency/accuracy trade obvious; expert knobs stay organized and inspectable without overwhelming daily use.
4. **Sovereign on-device privacy:** Zero GMS, zero NNAPI, full Airplane Mode competence, transparent live telemetry on demand.

## Accessibility & Inclusion

- Minimum 48x48 dp touch targets with >= 8 dp spacing on all interactive controls.
- High-contrast OLED dark palette (>= 4.5:1 body, >= 3:1 large text) plus crisp Light theme option.
- All typography in `sp` following Material 3 type scale; tabular numerals (`tnum`) for live metrics.
- Honor system `BackHandler` / predictive Back gesture and system reduced-motion preferences.
