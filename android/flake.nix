{
  description = "libretrans Android App & Pure-AOSP KVM Emulator Dev/E2E Shell (GrapheneOS Pixel 10 Pro)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      flake-utils,
      rust-overlay,
    }:
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = import nixpkgs {
          inherit system;
          overlays = [ (import rust-overlay) ];
          config = {
            allowUnfree = true;
            android_sdk.accept_license = true;
          };
        };

        platformVersion = "36";
        buildToolsVersion = "36.0.0";
        ndkVersion = "26.1.10909125";
        avdName = "libretrans-aosp-x86_64-36";
        systemImage = "system-images;android-${platformVersion};default;x86_64";

        androidComposition = pkgs.androidenv.composeAndroidPackages {
          cmdLineToolsVersion = "13.0";
          platformToolsVersion = "37.0.1";
          buildToolsVersions = [ buildToolsVersion ];
          platformVersions = [ platformVersion ];
          abiVersions = [ "x86_64" ];
          includeNDK = true;
          ndkVersions = [ ndkVersion ];
          includeSources = false;
          includeEmulator = true;
          includeSystemImages = true;
          systemImageTypes = [ "default" ];
        };

        sdkRoot = "${androidComposition.androidsdk}/libexec/android-sdk";
        cmdlineBin = "${sdkRoot}/cmdline-tools/13.0/bin";

        rustToolchain = pkgs.rust-bin.stable.latest.default.override {
          targets = [
            "aarch64-linux-android"
            "x86_64-linux-android"
          ];
        };

        avdCreate = pkgs.writeShellScriptBin "libretrans-avd" ''
          set -euo pipefail
          name="''${1:-${avdName}}"
          export ANDROID_HOME="${sdkRoot}"
          export ANDROID_SDK_ROOT="${sdkRoot}"
          export ANDROID_AVD_HOME="''${ANDROID_AVD_HOME:-$HOME/.android/avd}"
          mkdir -p "$ANDROID_AVD_HOME"
          if "${cmdlineBin}/avdmanager" list avd 2>/dev/null | grep -q "Name: $name"; then
            echo "avd '$name' already exists" >&2
            exit 0
          fi
          echo "creating pure-AOSP zero-GMS avd '$name' from ${systemImage}" >&2
          echo no | "${cmdlineBin}/avdmanager" create avd \
            --name "$name" --package "${systemImage}" --device pixel_6 --force
          cfg="$ANDROID_AVD_HOME/$name.avd/config.ini"
          sed -i '/^disk.dataPartition.size/d; /^hw.ramSize/d; /^hw.keyboard/d' "$cfg"
          printf 'disk.dataPartition.size=8G\nhw.ramSize=4096M\nhw.keyboard=yes\n' >> "$cfg"
          echo "created '$name'. boot with: libretrans-emulator" >&2
        '';

        pythonGrpc = pkgs.python3.withPackages (p: [
          p.grpcio
          p.grpcio-tools
          p.protobuf
        ]);

        emulatorRun = pkgs.writeShellScriptBin "libretrans-emulator" ''
          set -euo pipefail
          name="''${1:-${avdName}}"
          if [ ! -e /dev/kvm ]; then
            echo "no /dev/kvm -- refusing slow software emulation" >&2
            exit 1
          fi
          export ANDROID_HOME="${sdkRoot}"
          export ANDROID_SDK_ROOT="${sdkRoot}"
          export ANDROID_AVD_HOME="''${ANDROID_AVD_HOME:-$HOME/.android/avd}"
          audio_args=(-no-audio)
          if [ -n "''${LIBRETRANS_EMU_GRPC_PORT:-}" ]; then
            audio_args=(-audio none -grpc "''${LIBRETRANS_EMU_GRPC_PORT}" -allow-host-audio)
          fi
          exec "${sdkRoot}/emulator/emulator" -avd "$name" \
            -no-window "''${audio_args[@]}" -no-snapshot -gpu swiftshader_indirect \
            -feature GLDirectMem,HasSharedSlotsHostMemoryAllocator \
            -no-boot-anim -partition-size 8192 -memory 4096 "''${@:2}"
        '';

        waitForBoot = pkgs.writeShellScriptBin "libretrans-wait-boot" ''
          set -euo pipefail
          adb="${sdkRoot}/platform-tools/adb"
          serial_args=()
          if [ -n "''${ANDROID_SERIAL:-}" ]; then
            serial_args=(-s "$ANDROID_SERIAL")
          fi
          deadline=$(( $(date +%s) + ''${1:-300} ))
          "$adb" start-server >/dev/null 2>&1 || true
          echo "waiting for emulator..." >&2
          "$adb" "''${serial_args[@]}" wait-for-device
          while [ "$(date +%s)" -lt "$deadline" ]; do
            if [ "$("$adb" "''${serial_args[@]}" shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" = "1" ]; then
              until "$adb" "''${serial_args[@]}" shell dumpsys user 2>/dev/null | grep -q '0=RUNNING_UNLOCKED'; do
                [ "$(date +%s)" -lt "$deadline" ] || break
                sleep 2
              done
              echo "emulator boot completed" >&2
              exit 0
            fi
            sleep 2
          done
          echo "emulator did not finish booting before deadline" >&2
          exit 1
        '';
      in
      {
        packages = {
          emulator-sdk = androidComposition.androidsdk;
          rust-android = rustToolchain;
          avd = avdCreate;
          emulator = emulatorRun;
          wait-boot = waitForBoot;
        };

        devShells.default = pkgs.mkShell {
          packages = [
            androidComposition.androidsdk
            pkgs.jdk21
            pkgs.cargo-ndk
            pkgs.gradle_9
            pythonGrpc
            rustToolchain
            avdCreate
            emulatorRun
            waitForBoot
          ];

          ANDROID_HOME = sdkRoot;
          ANDROID_SDK_ROOT = sdkRoot;
          ANDROID_NDK_HOME = "${sdkRoot}/ndk/${ndkVersion}";
          ANDROID_NDK_ROOT = "${sdkRoot}/ndk/${ndkVersion}";

          shellHook = ''
            export JAVA_HOME="$(dirname "$(dirname "$(readlink -f "$(command -v java)")")")"
            export GRADLE_OPTS="-Dorg.gradle.project.android.aapt2FromMavenOverride=$ANDROID_HOME/build-tools/${buildToolsVersion}/aapt2"
            export ANDROID_AVD_HOME="''${ANDROID_AVD_HOME:-$HOME/.android/avd}"
            mkdir -p "$ANDROID_AVD_HOME"

            echo "libretrans android devshell: sdk ${platformVersion} / build-tools ${buildToolsVersion} / ndk ${ndkVersion}" >&2
            echo "  libretrans-avd        create pure-AOSP zero-GMS ${avdName} AVD" >&2
            echo "  libretrans-emulator   boot headless KVM emulator" >&2
            echo "  libretrans-wait-boot  wait until sys.boot_completed=1" >&2
          '';
        };
      }
    );
}
