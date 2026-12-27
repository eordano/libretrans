#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

exec nix develop "path:$ROOT_DIR/android" --command bash -euo pipefail -c '
  cd "'"$ROOT_DIR"'"
  echo "=== 1. Building Rust JNI (arm64-v8a + x86_64 + host) ==="
  ./scripts/build-android-jni.sh

  echo "=== 2. Running unit tests & building universal debug APK ==="
  cd android
  ./gradlew :app:testDebugUnitTest :app:assembleDebug --no-daemon

  echo "=== 3. Running live pure-AOSP KVM Emulator E2E suite ==="
  cd "'"$ROOT_DIR"'"
  python3 android/e2e/run_e2e.py \
    --apk android/app/build/outputs/apk/debug/app-debug.apk \
    --out results/android-e2e
'
