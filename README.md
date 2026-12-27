# libretrans

On-device, bare-metal NPU real-time voice translation workspace, Android app (Jetpack Compose, zero GMS, 16 KB page-aligned JNI), and iOS app (SwiftUI + C FFI), structured after [`speaches-plus`](https://github.com/eordano/speaches-plus) conventions (centralized `defaults.rs`, typed audio/session state machine with RFC v3 barge-in invariants, and comment-free Rust source files).

## Stacks

The **default stack** is always compiled in and enabled out of the box. All **5 alternative stacks** are **disabled by default** at both compile time (optional Cargo features, none in `default = []`) and runtime (require explicit `LIBRETRANS_ENABLE_ALT_<NAME>=1`, `LIBRETRANS_STACK=<id>`, or `--enable-alt`).

| Stack ID | Default? | Cargo Feature | Runtime Opt-In Env | Pipeline | Target Accelerator | Est. RAM / First Audio / Power |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| `default` | **Enabled** | *(always on)* | — | **Silero VAD v5 + Cohere Transcribe + Gated Fusion Turn-Taking + Streaming LLM + Qwen3-TTS 12Hz** | CUDA / Host | 2800 MB / 1100 ms / 2.2 W |
| `alt-sherpa-qnn` | Disabled | `alt-sherpa-qnn` | `LIBRETRANS_ENABLE_ALT_SHERPA_QNN=1` | Ten-VAD/Silero + `sherpa-onnx` Zipformer streaming ASR + Bergamot/NLLB-200 INT8 + VITS/Matcha TTS | Qualcomm Hexagon HTP (QNN) | 1150 MB / 680 ms / 1.1 W |
| `alt-hymt-llamacpp` | Disabled | `alt-hymt-llamacpp` | `LIBRETRANS_ENABLE_ALT_HYMT_LLAMACPP=1` | Energy/Silero VAD + `whisper.cpp` + Tencent HY-MT2/3 (`llama.cpp` Hexagon prefill, Sherry 1.25-bit / Q4_K_M) + Kokoro-82M TTS | Qualcomm Hexagon HTP / Vulkan | 1350 MB / 920 ms / 1.4 W |
| `alt-litert-gemma` | Disabled | `alt-litert-gemma` | `LIBRETRANS_ENABLE_ALT_LITERT_GEMMA=1` | Local VAD+AEC + SenseVoice-Small/Moonshine + Google TranslateGemma 4B (LiteRT-LM AOT) + Timbre Voice-Clone TTS | MediaTek NeuroPilot AOT (`AHardwareBuffer`) | 2450 MB / 890 ms / 1.5 W |
| `alt-hibiki-s2s` | Disabled | `alt-hibiki-s2s` | `LIBRETRANS_ENABLE_ALT_HIBIKI_S2S=1` | Unified 12.5 Hz (80 ms) multistream S2S (Hibiki-1B/2B RVQ + dynamic CFG) | Apple Neural Engine / NPU | 1650 MB / 560 ms / 1.3 W |
| `alt-sme2-executorch` | Disabled | `alt-sme2-executorch` | `LIBRETRANS_ENABLE_ALT_SME2_EXECUTORCH=1` | Zero-copy ring VAD + KleidiAI/SME2 streaming encoder + ExecuTorch `.pte` static-arena decoder + Audio-locked VITS TTS | ARMv9 SME2 / KleidiAI | 1480 MB / 740 ms / 1.25 W |

## Usage

```sh
# Default build (only default stack compiled in)
cargo test --offline
cargo run --offline -- --list-stacks
cargo run --offline -- --simulate-turn --src en --tgt es --text "Where is the exit?"

# Build with all 5 alternative stacks compiled in (still disabled at runtime by default)
cargo test --all-features --offline
cargo run --features all-alternatives --offline -- --list-stacks

# Opt into an alternative stack at runtime
LIBRETRANS_ENABLE_ALT_SHERPA_QNN=1 \
  cargo run --features alt-sherpa-qnn --offline -- \
    --stack alt-sherpa-qnn --simulate-turn --src en --tgt es

# Android native JNI + debug APK (inside the Nix dev shell)
nix develop ./android
./scripts/build-android-jni.sh
cd android && ./gradlew :app:testDebugUnitTest :app:assembleDebug
```

See [`IMPLEMENTATION.md`](IMPLEMENTATION.md) for architecture details, [`DESIGN.md`](DESIGN.md) for the Android Material 3 design system, and [`PRODUCT.md`](PRODUCT.md) for product requirements.
