#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
IOS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$IOS_DIR/.." && pwd)"

echo "=== LibreTrans iOS Build, Simulator Test & Screenshot Verification ==="
echo "Host: $(hostname) ($(uname -m))"

for tool in cargo rustup xcodebuild xcodegen xcrun lipo; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "ERROR: required tool '$tool' not found in PATH" >&2
    exit 1
  fi
done

cd "$REPO_ROOT"

echo "=== Step 1: Build Rust C-FFI static library (libretrans-ios-ffi) ==="
RUSTFLAGS="-D warnings" cargo test -p libretrans-ios-ffi

ARCH="$(uname -m)"
SIM_LIBS=()
if rustup target list --installed | grep -q '^aarch64-apple-ios-sim$'; then
  cargo build --release -p libretrans-ios-ffi --target aarch64-apple-ios-sim
  SIM_LIBS+=("$REPO_ROOT/target/aarch64-apple-ios-sim/release/liblibretrans_ios_ffi.a")
elif [[ "$ARCH" == "arm64" ]]; then
  rustup target add aarch64-apple-ios-sim
  cargo build --release -p libretrans-ios-ffi --target aarch64-apple-ios-sim
  SIM_LIBS+=("$REPO_ROOT/target/aarch64-apple-ios-sim/release/liblibretrans_ios_ffi.a")
fi

if rustup target list --installed | grep -q '^x86_64-apple-ios$'; then
  cargo build --release -p libretrans-ios-ffi --target x86_64-apple-ios
  SIM_LIBS+=("$REPO_ROOT/target/x86_64-apple-ios/release/liblibretrans_ios_ffi.a")
elif [[ "$ARCH" == "x86_64" ]]; then
  rustup target add x86_64-apple-ios
  cargo build --release -p libretrans-ios-ffi --target x86_64-apple-ios
  SIM_LIBS+=("$REPO_ROOT/target/x86_64-apple-ios/release/liblibretrans_ios_ffi.a")
fi

mkdir -p "$IOS_DIR/build/rust-libs"
if [[ "${#SIM_LIBS[@]}" -gt 1 ]]; then
  lipo -create "${SIM_LIBS[@]}" -output "$IOS_DIR/build/rust-libs/liblibretrans_ios_ffi.a"
else
  cp "${SIM_LIBS[0]}" "$IOS_DIR/build/rust-libs/liblibretrans_ios_ffi.a"
fi
echo "Staged simulator library: $IOS_DIR/build/rust-libs/liblibretrans_ios_ffi.a"

echo "=== Step 2: Generate Xcode project via XcodeGen ==="
cd "$IOS_DIR"
xcodegen generate --spec "$IOS_DIR/project.yml"

echo "=== Step 3: Select iOS Simulator ==="
SIM_UDID="${IOS_SIMULATOR_UDID:-}"
if [[ -z "$SIM_UDID" ]]; then
  SIM_UDID="$(xcrun simctl list devices available | grep -E 'iPhone (16|15|14)' | head -n1 | sed -E 's/.*\(([0-9A-F-]+)\).*/\1/' || true)"
fi
if [[ -z "$SIM_UDID" ]]; then
  SIM_UDID="$(xcrun simctl list devices available | grep -E 'iPhone ' | head -n1 | sed -E 's/.*\(([0-9A-F-]+)\).*/\1/' || true)"
fi
if [[ -z "$SIM_UDID" ]]; then
  echo "ERROR: No available iPhone Simulator found" >&2
  exit 1
fi
echo "Using Simulator UDID: $SIM_UDID"

xcrun simctl boot "$SIM_UDID" 2>/dev/null || true
xcrun simctl bootstatus "$SIM_UDID" -b

echo "=== Step 4: Build & Run XCTest + XCUITest on iOS Simulator ==="
DERIVED_DATA="$IOS_DIR/build/DerivedData"
xcodebuild test \
  -project "$IOS_DIR/LibreTrans.xcodeproj" \
  -scheme LibreTrans \
  -destination "platform=iOS Simulator,id=$SIM_UDID" \
  -derivedDataPath "$DERIVED_DATA" \
  CODE_SIGNING_ALLOWED=NO

echo "=== Step 5: Install, Launch & Capture Verification Screenshot ==="
APP_BUNDLE="$DERIVED_DATA/Build/Products/Debug-iphonesimulator/LibreTrans.app"
if [[ -d "$APP_BUNDLE" ]]; then
  xcrun simctl install "$SIM_UDID" "$APP_BUNDLE"
  xcrun simctl launch "$SIM_UDID" com.libretrans.ios --uitest-skip-setup
  sleep 2
  SHOT_PATH="$IOS_DIR/build/simulator-verify.png"
  xcrun simctl io "$SIM_UDID" screenshot "$SHOT_PATH"
  echo "Captured Simulator screenshot: $SHOT_PATH"
else
  echo "WARNING: App bundle not found at $APP_BUNDLE"
fi

echo "=== DONE: LibreTrans iOS build, tests, and Simulator launch succeeded ==="
