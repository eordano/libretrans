# Implementation Notes

Following `speaches-plus`, source files in `libretrans` are intentionally comment-free (`//`/`///` omitted) and all numeric/env defaults live in `defaults.rs` per crate. Design rationale and hardware contracts live here.

## Workspace Layout

```
libretrans/
  Cargo.toml                             workspace root; default = [], opt-in alt-* features
  src/
    lib.rs                               StackRegistry (compile-time + runtime opt-in gating)
    main.rs                              CLI (--list-stacks, --stack, --enable-alt, --simulate-turn)
  tests/
    registry_and_stacks.rs               default-disabled + all-features integration tests
  crates/
    libretrans-core/                     shared defaults, typed audio, RFC v3 state machine, EOU, chunker, BT routing
    libretrans-default/                  default enabled stack: Silero + Cohere + Turn taking + LLM + Qwen3TTS
    libretrans-alt-sherpa-qnn/           alt 1: sherpa-onnx + Qualcomm QNN Hexagon HTP + Bergamot/NLLB + VITS/Matcha
    libretrans-alt-hymt-llamacpp/        alt 2: whisper.cpp + Tencent HY-MT2/3 (llama.cpp Hexagon/Sherry) + Kokoro-82M
    libretrans-alt-litert-gemma/         alt 3: SenseVoice-Small + TranslateGemma 4B (LiteRT-LM/NeuroPilot AOT) + voice clone
    libretrans-alt-hibiki-s2s/           alt 4: unified 12.5 Hz multistream S2S (Hibiki-1B/2B RVQ + CFG)
    libretrans-alt-sme2-executorch/      alt 5: ARMv9 SME2 / KleidiAI + ExecuTorch .pte static arena + word-locked VITS
```

## Shared Contracts (`libretrans-core`)

- **RFC v3 State Machine (`state.rs`)**: `SessionPhase`, `VadPhase`, `RespPhase`, monotonic `Epoch`, mutual exclusion (`vad.speaking => resp not in {Created, Streaming, Drain}`), and atomic `played_ms` snapshot on barge-in.
- **EOU Turn-Taking (`eou.rs`)**: `EouKind`, `Eagerness`, `FusionRule` (`noisy_or`, `max`, `mean`, `weighted`, `gated` following Chen et al. 2022), `sigmoid_lerp`, and fast-commit on garbage probabilities.
- **Bluetooth Routing (`audio.rs`)**: defaults to `AsymmetricPhoneMicA2dpOut` (phone mic in + stereo A2DP out) with negotiation to `LeAudioIsochronousLc3` or `DualPhoneBleRelay`, explicitly guarding against accidental downgrade to narrowband Classic HFP/SCO.
- **Streaming Overlap (`chunker.rs`)**: `PrefixStabilizer` (LocalAgreement / Wait-k word prefix commit) and `ClauseChunker` (flushes first clause at >=6 words on soft punctuation or immediately on strong punctuation).

## Double-Gated Disabled-by-Default Policy

Every alternative stack enforces two independent gates:
1. **Compile-time Cargo feature**: `alt-*` features are optional dependencies excluded from `default = []`.
2. **Runtime opt-in**: each `Config::default()` sets `enabled = false`. Construction via `Stack::new(cfg)` or `Stack::from_env()` returns `PipelineError::Disabled` unless `LIBRETRANS_ENABLE_ALT_<NAME>=1` or `LIBRETRANS_STACK=<id>` (or explicit `cfg.enabled = true` / `--enable-alt`) is supplied.

## Alternative Stack Highlights

1. **`libretrans-alt-sherpa-qnn`**: Snapdragon SoC dispatch (`SM8550`/`SM8650`/`SM8750` -> Hexagon `v73`/`v75`/`v79`/`v81`), required QNN `.so` stub & `.bin` context-binary resolution, streaming Zipformer + `PrefixStabilizer`, Bergamot/NLLB-200 INT8 routing, thermal chunk widening (`600..1600 ms`), VITS/Matcha clause TTS.
2. **`libretrans-alt-hymt-llamacpp`**: `whisper.cpp` GGML runner + silence pre-gate, Tencent HY-MT2 (33 langs, 1.25-bit Sherry 440 MB / Q4_K_M 1100 MB) and HY-MT3 (102 langs) on `llama.cpp` Hexagon HTP FastRPC prefill, rolling KV window, Kokoro-82M IPA cleaner + 510-token chunker, dual-phone BLE relay (`RTranslator` pattern), thermal auto-downgrade (`Q4KM -> Sherry125Bit`).
3. **`libretrans-alt-litert-gemma`**: LiteRT `CompiledModel` AOT for MediaTek NeuroPilot (`Dimensity 8300/9300/9400`) with zero-copy `AHardwareBuffer` descriptors and explicit rejection of deprecated Android NNAPI, SenseVoice-Small `<|...|>` tag stripping, TranslateGemma 55-language allowlist + Gemma 3 prompt format, local speaker timbre enrollment + voice-cloned TTS.
4. **`libretrans-alt-hibiki-s2s`**: Unified 12.5 Hz (1280 samples @ 16 kHz -> 1920 samples @ 24 kHz) Mimi RVQ encoder/decoder, FP16 precision guardrails for multi-codebook embeddings + INT8 backbone, dynamic CFG scale (`1.0..=3.0`) balancing speaker prosody vs linguistic fidelity, thermal delay-frame widening, instant RVQ ring buffer flush on barge-in.
5. **`libretrans-alt-sme2-executorch`**: ARMv9 ISA dispatch (`SME2 -> SVE2 -> NeonDotProd -> PortableScalar`), KleidiAI `Qc8wMatmul` / `Int4PackedGemm` kernels, ExecuTorch `.pte` `ProgramDescriptor` + fixed-size bump `PlannedArena` (zero heap allocation inside decode loop), audio-locked `WordAudioSpan` highlighting with exact barge-in truncation.
