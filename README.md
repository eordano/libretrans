# libretrans

An open-source, simultaneous multi-speaker spatial voice interpreter — zero Google Play Services, zero cloud lock-in — built around a zero-dependency Rust core (`libretrans-core` + 6 pipeline stacks), a native Android app (Jetpack Compose, 16 KB page-aligned JNI, GrapheneOS-ready), and a native iOS app (SwiftUI + C FFI).

Switch instantly between a self-hosted [`speaches-plus`](https://github.com/eordano/speaches-plus) online backend and 100% Airplane-Mode on-device neural inference without losing conversation state, speaker identities, or spatial seating.

```sh
# Run the zero-dependency Rust test suite and CLI simulation
cargo test --offline
cargo run --offline -- --list-stacks
cargo run --offline -- --simulate-turn --src en --tgt es --text "Where is the exit?"

# Build the Android native JNI libraries and debug APK (Nix Flake)
nix develop ./android -c ./scripts/build-android-jni.sh
nix develop ./android -c bash -c 'cd android && ./gradlew :app:testDebugUnitTest :app:assembleDebug'
```

## Advantages & Uses

**What `libretrans` does well:**

- **Dual-mode Online + 100% Offline interpretation**: toggle between a configurable OpenAI-compatible [`speaches-plus`](https://github.com/eordano/speaches-plus) server (Silero VAD + Cohere Transcribe + streaming LLM + Qwen3-TTS / Kokoro + MossFormer2 separation) and full on-device inference (Parakeet TDT 0.6B v3 / Cohere Transcribe Nano + ExecuTorch `.pte` KV-INT4 MarianMT + TIGER/WeSep separation + NeuTTS Mini 1 zero-shot voice cloning).
- **Multi-speaker spatial audio & Big Clock Radar**: tracks unlimited concurrent speakers with multi-prototype ReDimNet2 voiceprints and streaming diarization (Sortformer v2.1), separates simultaneous overlapping voices (MossFormer2 online; TIGER-small + WeSep BSRNN target-speaker extraction offline), renders 48 kHz binaural HRTF spatial audio onto a virtual conference table, and shows every speaker's position, original speech, translation, and live playback progress on an interactive 12-hour radar.
- **Wideband Bluetooth protection & head tracking**: defaults to asymmetric phone-mic input + stereo A2DP / LE Audio LC3 output, explicitly guarding against Classic Bluetooth HFP/SCO downgrade (which collapses stereo 48 kHz audio to narrowband telephony). Supports head-tracking rotation on iOS (`CMHeadphoneMotionManager`) and direct Bluetooth RFCOMM spatial/head-tracking control for Jabra Elite 10 earbuds on Android with no proprietary companion app.
- **RFC v3 barge-in, audio-locked highlighting & echo cancellation**: per-track monotonic-epoch session state machine with millisecond-exact barge-in truncation, word-by-word highlighting locked to `AudioTrack` / `AVAudioEngine` playback head position, neural language identification, and dual-layer NLMS acoustic echo cancellation for loudspeaker mode.
- **One zero-dependency Rust core everywhere**: 10 crates in one workspace (`0` external crate dependencies in Rust, comment-free sources, `RUSTFLAGS="-D warnings"` clean), shared across the native CLI, Android `arm64-v8a`/`x86_64` JNI (`liblibretrans_jni.so`), and iOS C FFI (`liblibretrans_ios_ffi`).

**When to use something else:**

- **Offline batch transcription or video subtitling**: use `whisper.cpp` or [`speaches-plus`](https://github.com/eordano/speaches-plus) directly — `libretrans` is optimized for live conversational turn-taking, overlap separation, and low-TTFA streaming playback.
- **Zero-setup consumer cloud translation**: Apple AirPods Live Translation or Google Translate Live require no model downloads or self-hosted servers, at the cost of proprietary ecosystems, GMS/cloud dependencies, and no multi-speaker spatial radar.
- **Broad rare-language coverage completely offline**: the bundled on-device ExecuTorch MarianMT `.pte` packs target European language pairs (`FR→EN`, `DE→EN`, `ES→EN`, `ES→DE`, `EN→ES`); for arbitrary language pairs, use Online mode with an OpenAI-compatible LLM backend.

## This project could be a prompt

`libretrans` was built with AI coding agents. Reordered into a clean build-from-scratch sequence (without intermediate detours), these 10 prompts cover everything needed to re-prompt an agent to build it end to end:

1. **Build the zero-dependency Rust core & multi-stack workspace**: Create a comment-free, zero-external-dependency Rust workspace (`libretrans-core`, `libretrans-default`, CLI, and 5 optional alternative NPU stacks: `alt-sherpa-qnn`, `alt-hymt-llamacpp`, `alt-litert-gemma`, `alt-hibiki-s2s`, `alt-sme2-executorch`) double-gated off at both compile time (Cargo features) and runtime (opt-in env/CLI). Centralize defaults in `defaults.rs`, enforce `RUSTFLAGS="-D warnings"`, and implement typed PCM audio buffers, an RFC v3 multi-track session state machine with monotonic epochs and barge-in mutual exclusion, Gated Fusion EOU turn-taking, Wait-k prefix stabilization, clause chunking, and a wideband Bluetooth routing policy (defaulting to asymmetric phone mic + stereo A2DP / LE Audio LC3 while guarding against narrowband HFP/SCO downgrade).
2. **Add multi-speaker diarization, neural LID, spatial mixing, and AEC in Rust**: Extend `libretrans-core` with an unlimited multi-prototype speaker registry (merge, split, forget, focus), frame-streaming diarization stitching with overlap detection, neural FastText language identification (no brittle text heuristics), a 48 kHz binaural HRTF ITD/ILD spatial mixer decoupled onto virtual conference-table seats with smart-stagger playback, post-VAD speech-only AGC, and dual-layer NLMS acoustic echo cancellation for loudspeaker mode.
3. **Formally verify invariants and stress-test edge cases**: Formally verify the multi-track turn-taking state machine and unlimited-speaker registry invariants (monotonic epoch gating, zero stale-audio leakage, no speaker-ID collisions, bounded utterance buffers, non-wedging recovery) and validate against synthetic interruption, silence, backchannel, and simultaneous-overlap audio cases.
4. **Build the Android Rust JNI bridge and 100% offline neural stack**: Add a 16 KB ELF page-aligned Rust JNI crate (`libretrans-android-jni` for `arm64-v8a`, `x86_64`, and host JVM) integrating ONNX Runtime streaming diarization (`Sortformer v2.1`), speaker embeddings (`ReDimNet2`), simultaneous speech separation (`TIGER-small` blind 2-speaker + `WeSep BSRNN` target-speaker extraction), and in-process `NeuTTS Mini 1` (`Q8_0` GGUF backbone, 24 kHz codec decoder, ~3 s zero-shot voice cloning, native word timings). Wire `Silero VAD v6 + Smart-Turn v3`, multilingual INT8 ASR (`Parakeet TDT 0.6B v3`, `Cohere Transcribe 2.0 Nano`, streaming `Zipformer`), pruned KV-cache INT4 ExecuTorch `.pte` MarianMT translation packs (`FR→EN`, `DE→EN`, `ES→EN`, `ES→DE`, `EN→ES`) with auto language detection, model export scripts, and a SHA-256 verified offline Model Pack Manager with startup auto-import.
5. **Implement the self-hosted Online streaming engine**: Build a streaming OpenAI-compatible client targeting [`speaches-plus`](https://github.com/eordano/speaches-plus) (clause-streaming HTTP/PCM and `/v1/realtime` WebSocket) combining Silero VAD, Cohere Transcribe, streaming LLM translation with strict `<utterance>` few-shot framing, Qwen3-TTS / Kokoro synthesis, and server-side MossFormer2 overlap separation. Add live health/RTT probing, circuit-breaker failover, and seamless Online↔Offline switching that preserves conversation history and speaker state.
6. **Design and build the zero-GMS Android app & Big Clock Radar UI**: Build a native Jetpack Compose + Material 3 Android 15/16 app (zero Google Play Services, zero AICore, zero deprecated NNAPI) with obsidian dark and daylight light acoustic themes. Include an interactive 12-hour **Big Clock Radar** with compass 12-o'clock recenter, live multi-speaker transcripts and translations, audio-locked word-by-word highlighting synced to `AudioTrack.playbackHeadPosition`, 180° Face-to-Face split mode, Picture-in-Picture captions, screen-off foreground service operation, speed/quality presets plus expert knobs, and speaker rename/focus/forget/merge controls with one-tap 1-second peak-word audio previews for borderline matches.
7. **Wire real-time head tracking and direct Bluetooth earbud control**: Rotate the binaural soundstage and radar live with head orientation, and add direct Bluetooth RFCOMM protocol commands to toggle spatial audio and head tracking on supported earbuds (such as Jabra Elite 10) without requiring any proprietary companion app.
8. **Port the full experience to iOS via shared Rust C FFI**: Add a C ABI crate (`libretrans-ios-ffi` with `libretrans_ios.h` and SwiftPM `CLibreTrans` module) and build a native SwiftUI iOS 17+ / macOS 14+ app with `AVAudioEngine`, `CMHeadphoneMotionManager` head tracking, Big Clock Radar, Online `speaches-plus` client, and Apple on-device offline translation, verified with XCTest unit and simulator test scripts.
9. **Package reproducible Nix toolchains and pure-AOSP KVM E2E tests**: Add a Nix Flake dev shell (`android/flake.nix`) provisioning Android SDK/NDK, JDK, Gradle, Rust Android targets, and a headless pure-AOSP zero-GMS KVM emulator, plus automated mic-to-speaker single- and multi-voice E2E tests and a `./scripts/verify.sh` Rust verification suite.
10. **Optimize mobile latency and harden for production release**: Tune ARMv9 SIMD/cache paths, cold-start latency, and thermal throttling; audit the codebase to eliminate null-assertion crashes, guard ExecuTorch outputs and foreground-service lifecycles, add R8/ProGuard JNI keep rules, and verify 16 KB page alignment on release APKs.

## Architecture

```mermaid
flowchart LR
  Mic["Mic / Stereo Capture"] --> AEC["Dual-Layer NLMS AEC\n& Post-VAD AGC"]
  AEC --> Core["libretrans-core (Rust, 0 deps)\nRFC v3 State · Gated EOU · FastText LID\nStreaming Diarization · Speaker Registry\nClause Chunker · 48 kHz Binaural HRTF Mixer"]

  Core --> Online["Online Mode (speaches-plus)\nMossFormer2 · Cohere Transcribe\nStreaming LLM · Qwen3-TTS / Kokoro"]
  Core --> Offline["Offline Mode (100% On-Device)\nSilero VAD · Sortformer v2.1 · ReDimNet2\nTIGER / WeSep · Parakeet TDT v3\nExecuTorch MarianMT INT4 · NeuTTS Mini 1"]

  Online --> Mixer["Spatial Mixer (48 kHz)\nAudio-Locked Word Spans"]
  Offline --> Mixer
  Mixer --> Out["Wideband A2DP / LE Audio LC3\n+ Big Clock Radar UI (Android / iOS)"]
```

### Repository Map

| Path | Language / Target | Purpose |
| :--- | :--- | :--- |
| [`crates/libretrans-core/`](crates/libretrans-core/) | Rust (0 deps) | Shared `defaults.rs`, typed audio, RFC v3 multi-track state machine, Gated Fusion EOU, FastText LID, streaming diarization, unlimited-speaker registry, binaural HRTF mixer, NLMS AEC, Bluetooth routing |
| [`crates/libretrans-default/`](crates/libretrans-default/) | Rust | Default enabled stack (`Silero + Cohere + EOU + LLM + Qwen3-TTS`) |
| [`crates/libretrans-alt-*/`](crates/) | Rust (optional) | 5 double-gated alternative NPU stacks (`sherpa-qnn`, `hymt-llamacpp`, `litert-gemma`, `hibiki-s2s`, `sme2-executorch`) |
| [`crates/libretrans-android-jni/`](crates/libretrans-android-jni/) | Rust → `cdylib` | Android 16 KB page-aligned JNI bridge, ONNX Runtime diarization/separation (`ort_diar`, `ort_sep`), NeuTTS Mini 1 runtime |
| [`crates/libretrans-ios-ffi/`](crates/libretrans-ios-ffi/) | Rust → C ABI | Static/dynamic C FFI (`include/libretrans_ios.h`) shared with Swift |
| [`android/`](android/) | Kotlin / Compose | Zero-GMS Android 15/16 app, Big Clock Radar, Face-to-Face split mode, PiP captions, Jabra RFCOMM controller, Nix KVM E2E flake |
| [`ios/`](ios/) | Swift / SwiftUI | Native iOS 17+ / macOS 14+ package, `AVAudioEngine`, `CMHeadphoneMotionManager`, Big Clock Radar, Online + Apple Offline engines |
| [`scripts/`](scripts/) | Shell / Python | JNI cross-build, verification suite, Android KVM E2E runner, ExecuTorch & ONNX separation model export scripts |

## Pipeline Stacks (Double-Gated Opt-In)

The **`default`** stack is always compiled in and enabled out of the box. All **5 alternative stacks** are **disabled by default** at both compile time (optional Cargo features, excluded from `default = []`) and runtime (require `LIBRETRANS_ENABLE_ALT_<NAME>=1`, `LIBRETRANS_STACK=<id>`, or `--enable-alt`).

| Stack ID | Default? | Cargo Feature | Runtime Opt-In Env | Pipeline | Target Accelerator | Est. RAM / First Audio / Power |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| `default` | **Enabled** | *(always on)* | — | **Silero VAD v5 + Cohere Transcribe + Gated Fusion EOU + Streaming LLM + Qwen3-TTS 12Hz** | CUDA / Host (`speaches-plus`) | 2800 MB / 1100 ms / 2.2 W |
| `alt-sherpa-qnn` | Disabled | `alt-sherpa-qnn` | `LIBRETRANS_ENABLE_ALT_SHERPA_QNN=1` | Ten-VAD/Silero + `sherpa-onnx` Zipformer + Bergamot/NLLB-200 INT8 + VITS/Matcha | Qualcomm Hexagon HTP (QNN) | 1150 MB / 680 ms / 1.1 W |
| `alt-hymt-llamacpp` | Disabled | `alt-hymt-llamacpp` | `LIBRETRANS_ENABLE_ALT_HYMT_LLAMACPP=1` | Energy/Silero VAD + `whisper.cpp` + Tencent HY-MT2/3 (`llama.cpp` Hexagon / Sherry) + Kokoro-82M | Qualcomm Hexagon HTP / Vulkan | 1350 MB / 920 ms / 1.4 W |
| `alt-litert-gemma` | Disabled | `alt-litert-gemma` | `LIBRETRANS_ENABLE_ALT_LITERT_GEMMA=1` | Local VAD+AEC + SenseVoice-Small/Moonshine + TranslateGemma 4B (LiteRT-LM AOT) + Voice-Clone TTS | MediaTek NeuroPilot AOT (`AHardwareBuffer`) | 2450 MB / 890 ms / 1.5 W |
| `alt-hibiki-s2s` | Disabled | `alt-hibiki-s2s` | `LIBRETRANS_ENABLE_ALT_HIBIKI_S2S=1` | Unified 12.5 Hz (80 ms) multistream S2S (Hibiki-1B/2B RVQ + dynamic CFG) | Apple Neural Engine / NPU | 1650 MB / 560 ms / 1.3 W |
| `alt-sme2-executorch` | Disabled | `alt-sme2-executorch` | `LIBRETRANS_ENABLE_ALT_SME2_EXECUTORCH=1` | Zero-copy ring VAD + KleidiAI/SME2 streaming encoder + ExecuTorch `.pte` static-arena decoder + Audio-locked VITS | ARMv9 SME2 / KleidiAI | 1480 MB / 740 ms / 1.25 W |

## Comparison

| Feature | **`libretrans`** | AirPods Live Translation | Google Translate Live | RTranslator |
| :--- | :---: | :---: | :---: | :---: |
| **100% Offline Airplane Mode** | Yes | Partial (Apple Intelligence) | Limited packs | Yes |
| **Zero GMS / Zero Proprietary Cloud** | Yes | No (Apple ecosystem) | No (Google/GMS) | Yes |
| **Self-Hosted High-Accuracy Online Mode** | Yes (`speaches-plus`) | No | No | No |
| **Multi-Speaker Spatial Audio & Radar UI** | Yes (unlimited speakers, HRTF) | No | No | No (1-to-1 / BLE) |
| **Simultaneous Overlap Separation** | Yes (MossFormer2 / TIGER+WeSep) | No | No | No |
| **On-Device Zero-Shot Voice Cloning** | Yes (NeuTTS Mini 1) | No | No | No |
| **Wideband Bluetooth HFP/SCO Guard** | Yes | Proprietary | No | Partial |
| **Platforms** | Android, iOS, Rust CLI | iOS + AirPods | Android / iOS | Android |
| **License** | AGPL-3.0-or-later | Proprietary | Proprietary | Apache-2.0 |

## Building & Usage

### 1. Rust Workspace & CLI

The Rust workspace builds completely offline with zero external crate dependencies:

```sh
# Full verification (default features, --all-features, per-feature builds, CLI smoke tests, 0-comment audit)
./scripts/verify.sh

# Inspect compiled/available stacks
cargo run --features all-alternatives --offline -- --list-stacks

# Opt into an alternative stack at runtime
LIBRETRANS_ENABLE_ALT_SHERPA_QNN=1 \
  cargo run --features alt-sherpa-qnn --offline -- \
    --stack alt-sherpa-qnn --simulate-turn --src en --tgt es
```

### 2. Android App (Zero-GMS, 16 KB Page-Aligned)

Enter the Nix dev shell in [`android/flake.nix`](android/flake.nix) (provisions Android SDK 36, NDK, JDK 21, Gradle 9, `cargo-ndk`, and Rust Android targets), or set `ANDROID_HOME` / `ANDROID_NDK_HOME` / `JAVA_HOME` manually:

```sh
nix develop ./android

# Compile 16 KB ELF-aligned arm64-v8a, x86_64, and host JNI libraries
./scripts/build-android-jni.sh

# Run JVM unit tests and assemble the debug APK
cd android
./gradlew :app:testDebugUnitTest :app:assembleDebug --no-daemon

# Optional: run the pure-AOSP KVM emulator end-to-end test suite
cd ..
./scripts/run-android-e2e.sh
```

### 3. iOS App (SwiftUI + Rust C FFI)

On macOS with Xcode and Rust installed:

```sh
cargo build --release -p libretrans-ios-ffi
./ios/scripts/build-and-test-simulator.sh
```

### 4. Online Backend (`speaches-plus`)

In **Settings → Server URL**, point `libretrans` at any OpenAI-compatible [`speaches-plus`](https://github.com/eordano/speaches-plus) server (defaults to `http://localhost:8000` in public builds) and tap **Test Connection**. When the server is unreachable or RTT exceeds the configured threshold, `libretrans` automatically falls back to Offline mode without dropping conversation history.

<details>
<summary>On-Device Offline Model Packs & Export Scripts</summary>

Offline mode loads model packs from the app's private `files/models/` directory via the in-app **Model Pack Manager** (HTTP download or local import with SHA-256 verification, plus automatic startup import of staged packs):

| Pack ID | Model | Role | Approx. Disk / RAM |
| :--- | :--- | :--- | :---: |
| `vad_eou_core` | Silero VAD v6 + Smart-Turn v3 | 16 kHz VAD & audio-text turn-taking (ONNX) | 11 MB / 35 MB |
| `parakeet_tdt_v3` | NVIDIA Parakeet TDT 0.6B v3 (INT8) | Primary on-device multilingual ASR (25 languages) | 640 MB / 520 MB |
| `cohere_transcribe_nano` | Cohere Transcribe 2.0 Nano (INT8) | Max-accuracy on-device ASR (14 languages) | 680 MB / 560 MB |
| `zipformer_streaming_fr` | Streaming Zipformer (INT8) | Low-RAM streaming transducer fallback | 120 MB / 220 MB |
| `marian_*_pte` | MarianMT KV-INT4 `.pte` (`fr_en`, `de_en`, `es_en`, `es_de`, `en_es`) | ExecuTorch XNNPACK/KleidiAI on-device translation | ~68 MB / 120 MB each |
| `sep_tiger_small` | TIGER-small 16k (ONNX) | Blind 2-speaker overlap separation (+13.2 dB SI-SDRi) | 8 MB / 45 MB |
| `sep_wesep_tse_int8` | WeSep BSRNN TSE (INT8 ONNX) | Voiceprint-guided target-speaker extraction (+14.0 dB SI-SDRi) | 17 MB / 70 MB |
| `neutts_mini_*` | NeuTTS Mini 1 (`Q8_0` GGUF backbone, decoder, voice encoder) | 9-language streaming TTS + ~3 s zero-shot voice cloning | 128 MB total / ~296 MB |

Model conversion scripts live in [`scripts/`](scripts/):
- [`scripts/export_marian_android.py`](scripts/export_marian_android.py) & [`scripts/export_executorch_pte.py`](scripts/export_executorch_pte.py) — export pruned KV-cache INT4 MarianMT `.pte` bundles for ExecuTorch.
- [`scripts/separation/export_mossformer2_onnx.py`](scripts/separation/export_mossformer2_onnx.py), [`scripts/separation/export_tiger_onnx.py`](scripts/separation/export_tiger_onnx.py), and [`scripts/separation/optimize_models.py`](scripts/separation/optimize_models.py) — export and quantize MossFormer2, TIGER-small, and WeSep TSE ONNX models.

</details>

## Documentation

- [`IMPLEMENTATION.md`](IMPLEMENTATION.md) — Workspace crate architecture, RFC v3 state invariants, double-gated opt-in policy, and alternative NPU stack highlights.
- [`DESIGN.md`](DESIGN.md) — Obsidian Acoustic Instrument Material 3 design system, typography, color roles, acoustic orb motion, and audio-locked highlighting contracts.
- [`PRODUCT.md`](PRODUCT.md) — Product requirements, operating context, accessibility guarantees, and zero-GMS constraints.

## License

GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`) — see [LICENSE](LICENSE).
