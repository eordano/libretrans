#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

ANDROID_SDK="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}"
if [[ -z "$ANDROID_SDK" ]]; then
  echo "ERROR: ANDROID_HOME / ANDROID_SDK_ROOT not set (enter 'nix develop ./android' or set ANDROID_HOME)" >&2
  exit 1
fi
NDK_DIR="${ANDROID_NDK_HOME:-$ANDROID_SDK/ndk/26.1.10909125}"
if [[ ! -d "$NDK_DIR/toolchains" ]] && [[ -d "$ANDROID_SDK/ndk-bundle/toolchains" ]]; then
  NDK_DIR="$ANDROID_SDK/ndk-bundle"
fi
NDK_BIN="$NDK_DIR/toolchains/llvm/prebuilt/linux-x86_64/bin"
ARM64_LINKER="$NDK_BIN/aarch64-linux-android28-clang"
X86_64_LINKER="$NDK_BIN/x86_64-linux-android28-clang"

if [[ ! -x "$ARM64_LINKER" ]]; then
  echo "ERROR: Android NDK clang linker not found at $ARM64_LINKER" >&2
  exit 1
fi

OUT_ARM64="$ROOT_DIR/android/app/src/main/jniLibs/arm64-v8a"
OUT_X86_64="$ROOT_DIR/android/app/src/main/jniLibs/x86_64"
OUT_HOST="$ROOT_DIR/android/app/build/native-host"
mkdir -p "$OUT_ARM64" "$OUT_X86_64" "$OUT_HOST"

ACTIVE_SYSROOT="$(rustc --print sysroot)"
if [[ -d "$ACTIVE_SYSROOT/lib/rustlib/aarch64-linux-android" ]]; then
  echo "=== Building arm64-v8a with active rustc toolchain (16KB ELF aligned) ==="
  RUSTFLAGS="-D warnings -C target-feature=+neon,+dotprod -C link-arg=-Wl,-z,max-page-size=16384 -C link-arg=-Wl,-z,common-page-size=16384" \
  CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$ARM64_LINKER" \
    cargo build --release --offline -p libretrans-android-jni --target aarch64-linux-android
  cp "$ROOT_DIR/target/aarch64-linux-android/release/liblibretrans_jni.so" "$OUT_ARM64/liblibretrans_jni.so"

  if [[ -d "$ACTIVE_SYSROOT/lib/rustlib/x86_64-linux-android" ]] && [[ -x "$X86_64_LINKER" ]]; then
    echo "=== Building x86_64 Android JNI for KVM emulator (16KB ELF aligned) ==="
    RUSTFLAGS="-D warnings -C link-arg=-Wl,-z,max-page-size=16384 -C link-arg=-Wl,-z,common-page-size=16384" \
    CARGO_TARGET_X86_64_LINUX_ANDROID_LINKER="$X86_64_LINKER" \
      cargo build --release --offline -p libretrans-android-jni --target x86_64-linux-android
    cp "$ROOT_DIR/target/x86_64-linux-android/release/liblibretrans_jni.so" "$OUT_X86_64/liblibretrans_jni.so"
  fi
else
  RUSTC_BIN="${LIBRETRANS_ANDROID_RUSTC:-$(command -v rustc)}"
  HOST_SYSROOT="$("$RUSTC_BIN" --print sysroot)"
  ANDROID_STD_DIR="${LIBRETRANS_ANDROID_RUST_STD:-}"
  if [[ -z "$ANDROID_STD_DIR" || ! -d "$ANDROID_STD_DIR/lib/rustlib/aarch64-linux-android" ]]; then
    echo "ERROR: rust target aarch64-linux-android not installed in active sysroot and LIBRETRANS_ANDROID_RUST_STD not set" >&2
    exit 1
  fi
  MERGED_SYSROOT="$ROOT_DIR/target/android-sysroot"
  rm -rf "$MERGED_SYSROOT"
  mkdir -p "$MERGED_SYSROOT/lib/rustlib"
  ln -s "$HOST_SYSROOT/bin" "$MERGED_SYSROOT/bin"
  ln -s "$HOST_SYSROOT/lib/rustlib/x86_64-unknown-linux-gnu" "$MERGED_SYSROOT/lib/rustlib/x86_64-unknown-linux-gnu"
  for f in "$HOST_SYSROOT"/lib/lib*.so*; do
    ln -s "$f" "$MERGED_SYSROOT/lib/$(basename "$f")"
  done
  ln -s "$ANDROID_STD_DIR/lib/rustlib/aarch64-linux-android" "$MERGED_SYSROOT/lib/rustlib/aarch64-linux-android"

  echo "=== Building arm64-v8a with merged Nix rust-std sysroot (16KB ELF aligned) ==="
  RUSTC="$RUSTC_BIN" \
  RUSTFLAGS="-D warnings --sysroot=$MERGED_SYSROOT -C target-feature=+neon,+dotprod -C link-arg=-Wl,-z,max-page-size=16384 -C link-arg=-Wl,-z,common-page-size=16384" \
  CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$ARM64_LINKER" \
    cargo build --release --offline -p libretrans-android-jni --target aarch64-linux-android
  cp "$ROOT_DIR/target/aarch64-linux-android/release/liblibretrans_jni.so" "$OUT_ARM64/liblibretrans_jni.so"
fi

echo "=== Building host x86_64 JNI for JVM unit tests ==="
RUSTFLAGS="-D warnings" \
  cargo build --release --offline -p libretrans-android-jni
cp "$ROOT_DIR/target/release/liblibretrans_jni.so" "$OUT_HOST/liblibretrans_jni.so"

ls -lh "$OUT_ARM64/liblibretrans_jni.so" "$OUT_HOST/liblibretrans_jni.so"
if [[ -f "$OUT_X86_64/liblibretrans_jni.so" ]]; then
  ls -lh "$OUT_X86_64/liblibretrans_jni.so"
  file "$OUT_X86_64/liblibretrans_jni.so"
fi
file "$OUT_ARM64/liblibretrans_jni.so" "$OUT_HOST/liblibretrans_jni.so"
