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

`libretrans` was built across two long agentic sessions (~95 iterative turns), starting from a blank Rust workspace and ending with daily-driver Android and iOS apps:

1. **Benchmark six bare-metal stacks in zero-dependency Rust**: design a comment-free, zero-dependency Rust workspace with a default server-backed stack (`Silero VAD + Cohere Transcribe + Gated Fusion EOU + Streaming LLM + Qwen3-TTS`) and 5 double-gated alternative NPU stacks (`sherpa-qnn`, `hymt-llamacpp`, `litert-gemma`, `hibiki-s2s`, `sme2-executorch`), then evaluate all 6 head-to-head on real FLEURS speech plus silence/backchannel stress clips.
2. **Build the zero-GMS Android app & reproducible KVM E2E rig**: turn the verified Rust core into a native Jetpack Compose Android app (16 KB ELF page-aligned `arm64-v8a`/`x86_64` JNI, zero GMS, zero NNAPI) with Online/Offline switching, speed/quality presets, and a Nix pure-AOSP KVM emulator test suite exercising real mic-to-speaker models end-to-end.
3. **Go multi-speaker, spatial, and voice-cloned**: explore open-source diarization, speaker embeddings, voice cloning, and microphone triangulation; run multi-agent architectural critiques; decouple virtual spatial seating from physical microphone direction-of-arrival; and build a real-time 48 kHz binaural HRTF mixer.
4. **Design the Big Clock Radar UI**: ask five agents to design competing visualizations for simultaneous multi-speaker transcripts, translations, speaker positions, and live word-by-word progress; converge on an interactive HTML prototype; and implement the Big Clock Radar, compass 12-o'clock recenter, and audio-locked highlighting in Compose.
5. **Control headphone head tracking directly**: wire native Bluetooth RFCOMM protocol commands to toggle Dolby spatial audio and head tracking on Jabra Elite 10 earbuds without ever installing the proprietary vendor app.
6. **Upgrade on-device ASR & multilingual MT pairs**: replace legacy Whisper-base pipelines with 2026-era multilingual on-device ASR (NVIDIA Parakeet TDT 0.6B v3 INT8 + Cohere Transcribe 2.0 Nano) and pruned KV-cache INT4 ExecuTorch `.pte` MarianMT models (`FR→EN`, `DE→EN`, `ES→EN`, `ES→DE`, `EN→ES`) with automatic language detection so you don't have to pick who speaks which language up front.
7. **Formally verify & fuzz the state machine**: model the turn-taking pipeline and unlimited-speaker registry in Rocq (Coq) to eliminate speaker-mismatch and barge-in races, remove arbitrary speaker/duration caps, and fuzz interruption and noise edge cases with synthetic datasets.
8. **Separate simultaneous overlapping voices**: add MossFormer2 separation on the GPU server (`speaches-plus`) and TIGER-small + WeSep BSRNN target-speaker extraction in Rust/ONNX on-device so overlapping speakers are split and translated independently.
9. **Bring zero-shot voice cloning on-device with NeuTTS Mini 1**: implement NeuTTS Mini 1 (`Q8_0` GGUF backbone, 24 kHz neural codec decoder, and ~3 s voice encoder) inside the Rust JNI layer for fast multilingual synthesis with native word timings.
10. **Port to iOS**: add a C FFI crate (`libretrans-ios-ffi`) and native SwiftUI iOS app (`AVAudioEngine`, `CMHeadphoneMotionManager` head tracking, Big Clock Radar, Online + Apple on-device offline engines) verified on the iOS simulator.
11. **Optimize for mobile hardware & streaming diarization**: probe ARMv9 cache/SIMD and mobile GPU break-even thresholds, bundle ReDimNet2 speaker embeddings, wire frame-streaming diarization (Sortformer v2.1), and tighten cold-start and warm TTFA across both modes.
12. **Add human-in-the-loop speaker tools & acoustic echo cancellation**: add one-tap 1-second peak-word audio previews when merging or forgetting borderline voices, replace heuristic language routing with neural LID, and implement dual-layer NLMS acoustic echo cancellation so loudspeaker mode subtracts playback from the mic.
13. **Harden for daily release**: run multi-agent correctness audits to eliminate force-unwraps (`!!`), guard ExecuTorch/Foreground Service edge cases, add R8/ProGuard JNI keep rules, auto-import staged offline model packs on startup, and validate real interruption clips end-to-end.
14. **Export cleanly**: strip temporary research harnesses and hardware labs, remove hardcoded build paths, and package the final Rust + Android + iOS codebase cleanly.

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
