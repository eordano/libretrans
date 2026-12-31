#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SRC_DIR="$ROOT_DIR/native/gguf-mt"
LLAMA_DIR="${LLAMA_CPP_DIR:-/tmp/llama-cpp-mt-build}"
BUILD_BASE="${GGUF_MT_BUILD_DIR:-/tmp/gguf-mt-build}"

if [[ ! -d "$LLAMA_DIR/include" ]]; then
  if [[ -n "${LLAMA_CPP_MIRROR:-}" && -d "$LLAMA_CPP_MIRROR" ]]; then
    git clone --depth 1 "file://$LLAMA_CPP_MIRROR" "$LLAMA_DIR"
  else
    git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
  fi
fi

ANDROID_SDK="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}"
if [[ -z "$ANDROID_SDK" ]]; then
  echo "ERROR: ANDROID_HOME / ANDROID_SDK_ROOT not set (enter 'nix develop ./android')" >&2
  exit 1
fi
NDK_DIR="${ANDROID_NDK_HOME:-$ANDROID_SDK/ndk/26.1.10909125}"
if [[ ! -d "$NDK_DIR/build/cmake" ]] && [[ -d "$ANDROID_SDK/ndk-bundle/build/cmake" ]]; then
  NDK_DIR="$ANDROID_SDK/ndk-bundle"
fi
TOOLCHAIN="$NDK_DIR/build/cmake/android.toolchain.cmake"
LLVM_STRIP="$NDK_DIR/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip"
LLVM_READELF="$NDK_DIR/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-readelf"

if [[ ! -f "$TOOLCHAIN" ]]; then
  echo "ERROR: Android NDK toolchain file not found at $TOOLCHAIN" >&2
  exit 1
fi

OUT_ARM64="$ROOT_DIR/android/app/src/main/jniLibs/arm64-v8a"
OUT_X86_64="$ROOT_DIR/android/app/src/main/jniLibs/x86_64"
OUT_HOST="$ROOT_DIR/android/app/build/native-host"
mkdir -p "$OUT_ARM64" "$OUT_X86_64" "$OUT_HOST"

JOBS="$(nproc)"

echo "=== Building Android arm64-v8a liblibretrans_gguf_mt.so (NEON+dotprod+i8mm, 16KB aligned) ==="
cmake -S "$SRC_DIR" -B "$BUILD_BASE-arm64" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR="$LLAMA_DIR" \
  -DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-28 \
  -DANDROID_STL=c++_static \
  -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON \
  -DGGML_CPU_KLEIDIAI=OFF \
  -DCMAKE_C_FLAGS="-march=armv8.2-a+dotprod+fp16+i8mm -ffunction-sections -fdata-sections" \
  -DCMAKE_CXX_FLAGS="-march=armv8.2-a+dotprod+fp16+i8mm -ffunction-sections -fdata-sections"
cmake --build "$BUILD_BASE-arm64" --target libretrans_gguf_mt -j "$JOBS"
cp "$BUILD_BASE-arm64/liblibretrans_gguf_mt.so" "$OUT_ARM64/liblibretrans_gguf_mt.so"
if [[ -x "$LLVM_STRIP" ]]; then
  "$LLVM_STRIP" --strip-unneeded "$OUT_ARM64/liblibretrans_gguf_mt.so"
fi

echo "=== Building Android x86_64 liblibretrans_gguf_mt.so (16KB aligned) ==="
cmake -S "$SRC_DIR" -B "$BUILD_BASE-x86_64" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR="$LLAMA_DIR" \
  -DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN" \
  -DANDROID_ABI=x86_64 \
  -DANDROID_PLATFORM=android-28 \
  -DANDROID_STL=c++_static \
  -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON \
  -DGGML_CPU_KLEIDIAI=OFF \
  -DGGML_AVX=OFF \
  -DGGML_AVX2=OFF \
  -DGGML_FMA=OFF \
  -DGGML_F16C=OFF \
  -DGGML_BMI2=OFF \
  -DCMAKE_C_FLAGS="-msse4.2 -ffunction-sections -fdata-sections" \
  -DCMAKE_CXX_FLAGS="-msse4.2 -ffunction-sections -fdata-sections"
cmake --build "$BUILD_BASE-x86_64" --target libretrans_gguf_mt -j "$JOBS"
cp "$BUILD_BASE-x86_64/liblibretrans_gguf_mt.so" "$OUT_X86_64/liblibretrans_gguf_mt.so"
if [[ -x "$LLVM_STRIP" ]]; then
  "$LLVM_STRIP" --strip-unneeded "$OUT_X86_64/liblibretrans_gguf_mt.so"
fi

echo "=== Building host x86_64 liblibretrans_gguf_mt.so ==="
cmake -S "$SRC_DIR" -B "$BUILD_BASE-host" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR="$LLAMA_DIR" \
  -DGGML_CPU_KLEIDIAI=OFF \
  -DCMAKE_C_FLAGS="-march=x86-64-v3 -ffunction-sections -fdata-sections" \
  -DCMAKE_CXX_FLAGS="-march=x86-64-v3 -ffunction-sections -fdata-sections"
cmake --build "$BUILD_BASE-host" --target libretrans_gguf_mt -j "$JOBS"
cp "$BUILD_BASE-host/liblibretrans_gguf_mt.so" "$OUT_HOST/liblibretrans_gguf_mt.so"

echo "=== Verification: sizes & 16KB ELF LOAD alignment ==="
ls -lh "$OUT_ARM64/liblibretrans_gguf_mt.so" "$OUT_X86_64/liblibretrans_gguf_mt.so" "$OUT_HOST/liblibretrans_gguf_mt.so"
for so in "$OUT_ARM64/liblibretrans_gguf_mt.so" "$OUT_X86_64/liblibretrans_gguf_mt.so"; do
  echo "--- readelf -l $so ---"
  "$LLVM_READELF" -l "$so" | grep -E "LOAD|Align"
done
