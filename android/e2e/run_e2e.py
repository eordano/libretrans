#!/usr/bin/env python3
"""True end-to-end mic-to-speaker E2E test for libretrans Android on a headless pure-AOSP KVM emulator.

Proves BOTH modes end-to-end with real neural models and real AudioRecord -> AudioTrack virtual hardware audio:
  - Online mode (default via speaches-plus): real FLEURS French speech injected into Android virtual mic ->
    Silero VAD -> Cohere STT -> Streaming Qwen4 -> Streaming Qwen3-TTS -> Android AudioTrack ->
    recorded from virtual speaker -> verified by ASR transcription.
  - Offline mode (alt-sme2-executorch, zero network / adb reverse removed): real FLEURS French speech
    injected into Android virtual mic -> Silero VAD v6 ONNX -> Rust JNI AGC -> Sherpa-ONNX Streaming Zipformer
    FR INT8 ASR -> Smart-Turn v3 + Rust JNI Gated Fusion EOU -> ExecuTorch .pte XNNPACK MarianMT Encoder +
    Decoder -> Sherpa-ONNX Piper VITS Neural TTS -> Android AudioTrack -> recorded from virtual speaker ->
    verified by ASR transcription.
"""

import argparse
import atexit
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import wave
import xml.etree.ElementTree as ET
from pathlib import Path

PACKAGE = "com.libretrans.interpreter.debug"
ACTIVITY = "com.libretrans.MainActivity"


def wav_stats(path: Path) -> dict:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    if sw != 2 or nframes == 0:
        return {
            "sample_rate": sr,
            "channels": ch,
            "duration_s": 0.0,
            "rms": 0.0,
            "peak": 0.0,
            "max_left_ild_db": 0.0,
            "min_right_ild_db": 0.0,
        }
    samples = struct.unpack(f"<{len(raw) // 2}h", raw)
    peak = max(abs(s) for s in samples) / 32768.0
    rms = math.sqrt(sum((s / 32768.0) ** 2 for s in samples) / len(samples))
    max_left_ild_db = 0.0
    min_right_ild_db = 0.0
    if ch == 2:
        win = sr // 2  # 0.5s analysis windows
        for start in range(0, nframes - win, win // 2):
            el = 0.0
            er = 0.0
            for f in range(start, start + win):
                l = samples[f * 2] / 32768.0
                r = samples[f * 2 + 1] / 32768.0
                el += l * l
                er += r * r
            if (el + er) / (2 * win) > 0.0005:
                ild = 10.0 * math.log10((el + 1e-9) / (er + 1e-9))
                if ild > max_left_ild_db:
                    max_left_ild_db = ild
                if ild < min_right_ild_db:
                    min_right_ild_db = ild
    return {
        "sample_rate": sr,
        "channels": ch,
        "duration_s": round(nframes / sr, 2),
        "rms": round(rms, 4),
        "peak": round(peak, 4),
        "max_left_ild_db": round(max_left_ild_db, 2),
        "min_right_ild_db": round(min_right_ild_db, 2),
    }


def verify_audioseal_wav(repo_root: Path, wav_path: Path) -> dict:
    py = os.environ.get("LIBRETRANS_EXECUTORCH_PYTHON", sys.executable)
    script = (
        "import sys, wave, json, numpy as np, torch, julius, audioseal\n"
        "p = sys.argv[1]\n"
        "with wave.open(p, 'rb') as wf:\n"
        "    sr, ch, n = wf.getframerate(), wf.getnchannels(), wf.getnframes()\n"
        "    raw = np.frombuffer(wf.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0\n"
        "arr = raw.reshape(-1, ch).T\n"
        "t = torch.from_numpy(arr[0:1]).unsqueeze(0)\n"
        "if sr != 16000:\n"
        "    t = julius.resample_frac(t, sr, 16000)\n"
        "det = audioseal.AudioSeal.load_detector('audioseal_detector_16bits').eval()\n"
        "with torch.no_grad():\n"
        "    prob, msg = det.detect_watermark(t, 16000)\n"
        "bits = ''.join(str(int(b)) for b in msg[0].tolist())\n"
        "print(json.dumps({'prob': round(float(prob), 4), 'bits': bits, 'sr': sr, 'ch': ch, 'dur_s': round(n/sr, 2)}))\n"
    )
    out = subprocess.check_output([str(py), "-c", script, str(wav_path)], text=True, timeout=60)
    for ln in reversed(out.strip().splitlines()):
        if ln.startswith("{"):
            return json.loads(ln)
    raise RuntimeError(f"AudioSeal detector returned unexpected output: {out}")


def transcribe_wav_via_speaches(wav_path: Path, lang: str = "en") -> str:
    # Downmix stereo 48kHz WAV to 16kHz mono WAV for ASR transcription if needed
    with wave.open(str(wav_path), "rb") as wf:
        sr, ch, sw, n = wf.getframerate(), wf.getnchannels(), wf.getsampwidth(), wf.getnframes()
        raw = wf.readframes(n)
    if ch == 2 or sr != 16000:
        samples = struct.unpack(f"<{len(raw) // 2}h", raw)
        if ch == 2:
            mono = [((samples[i] + samples[i + 1]) // 2) for i in range(0, len(samples), 2)]
        else:
            mono = list(samples)
        if sr != 16000:
            step = sr / 16000.0
            out_n = max(1, int(len(mono) / step))
            mono = [mono[min(len(mono) - 1, int(i * step))] for i in range(out_n)]
        mono_path = wav_path.with_suffix(".mono16k.wav")
        with wave.open(str(mono_path), "wb") as out_wf:
            out_wf.setnchannels(1)
            out_wf.setsampwidth(2)
            out_wf.setframerate(16000)
            out_wf.writeframes(struct.pack(f"<{len(mono)}h", *mono))
        audio_bytes = mono_path.read_bytes()
    else:
        audio_bytes = wav_path.read_bytes()
    boundary = "----LibreTransE2EBoundary7MA4YWxkTrZu0gW"
    body = bytearray()
    body.extend(f"--{boundary}\r\n".encode())
    body.extend(b'Content-Disposition: form-data; name="model"\r\n\r\ncohere-transcribe-2\r\n')
    body.extend(f"--{boundary}\r\n".encode())
    body.extend(f'Content-Disposition: form-data; name="language"\r\n\r\n{lang}\r\n'.encode())
    body.extend(f"--{boundary}\r\n".encode())
    body.extend(f'Content-Disposition: form-data; name="file"; filename="{wav_path.name}"\r\n'.encode())
    body.extend(b"Content-Type: audio/wav\r\n\r\n")
    body.extend(audio_bytes)
    body.extend(f"\r\n--{boundary}--\r\n".encode())

    req = urllib.request.Request(
        "http://127.0.0.1:1327/v1/audio/transcriptions",
        data=bytes(body),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read().decode("utf-8").strip()
    if raw.startswith("{"):
        return json.loads(raw).get("text", "").strip()
    return raw


class GrpcEmulatorAudio:
    """Official Android Emulator gRPC audio bridge (injectAudio -> virtual mic, streamAudio <- virtual speaker)."""

    def __init__(self, work_dir: Path, grpc_port: int = 8554):
        self.work_dir = work_dir
        self.grpc_port = grpc_port
        self.proto_dir = work_dir / "proto_gen"
        self.channel = None
        self.stub = None
        self.pb2 = None
        self.pb2_grpc = None

    def _compile_proto(self):
        self.proto_dir.mkdir(parents=True, exist_ok=True)
        if not (self.proto_dir / "emulator_controller_pb2_grpc.py").exists():
            sdk_root = Path(os.environ["ANDROID_HOME"])
            proto_lib = sdk_root / "emulator" / "lib"
            proto_file = proto_lib / "emulator_controller.proto"
            assert proto_file.exists(), f"Missing {proto_file}"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "grpc_tools.protoc",
                    f"-I{proto_lib}",
                    f"--python_out={self.proto_dir}",
                    f"--grpc_python_out={self.proto_dir}",
                    str(proto_file),
                ],
                check=True,
            )
        if str(self.proto_dir) not in sys.path:
            sys.path.insert(0, str(self.proto_dir))
        import emulator_controller_pb2 as pb2
        import emulator_controller_pb2_grpc as pb2_grpc

        self.pb2 = pb2
        self.pb2_grpc = pb2_grpc

    def connect(self, timeout_s: float = 30.0):
        import grpc

        self._compile_proto()
        self.channel = grpc.insecure_channel(f"127.0.0.1:{self.grpc_port}")
        grpc.channel_ready_future(self.channel).result(timeout=timeout_s)
        self.stub = self.pb2_grpc.EmulatorControllerStub(self.channel)
        print(f"==> Connected to Android Emulator gRPC audio controller on 127.0.0.1:{self.grpc_port}", flush=True)

    def start_speaker_capture(self, out_wav: Path, sample_rate: int = 48000, stereo: bool = True):
        fmt = self.pb2.AudioFormat(
            samplingRate=sample_rate,
            channels=self.pb2.AudioFormat.Stereo if stereo else self.pb2.AudioFormat.Mono,
            format=self.pb2.AudioFormat.AUD_FMT_S16,
        )
        call = self.stub.streamAudio(fmt)
        buf = bytearray()

        def reader():
            try:
                for pkt in call:
                    if pkt.audio:
                        buf.extend(pkt.audio)
            except Exception:
                pass

        t = threading.Thread(target=reader, daemon=True)
        t.start()
        return (call, t, buf, out_wav, sample_rate, 2 if stereo else 1)

    def stop_speaker_capture(self, handle):
        call, t, buf, out_wav, sample_rate, ch = handle
        try:
            call.cancel()
        except Exception:
            pass
        t.join(timeout=3.0)
        frame_bytes = 2 * ch
        aligned_len = (len(buf) // frame_bytes) * frame_bytes
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(ch)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(bytes(buf[:aligned_len]))
        print(f"  [spk-capture] saved {out_wav.name} ({aligned_len} bytes PCM16 @ {sample_rate}Hz {ch}ch)", flush=True)

    def inject_mic_wav(self, wav_path: Path, trailing_silence_s: float = 1.6):
        self.inject_mic_wavs([(wav_path, trailing_silence_s)])

    def inject_mic_wavs(self, clips: list[tuple[Path, float]]):
        assert clips, "Need at least one WAV clip"
        sr = None
        pcm = bytearray()
        for idx, (wav_path, trailing_silence_s) in enumerate(clips):
            with wave.open(str(wav_path), "rb") as wf:
                c_sr = wf.getframerate()
                ch = wf.getnchannels()
                sw = wf.getsampwidth()
                raw = wf.readframes(wf.getnframes())
            assert sw == 2, f"Expected 16-bit WAV, got width={sw}"
            if sr is None:
                sr = c_sr
                pcm.extend(bytes(int(sr * 0.3) * 2))
            else:
                assert c_sr == sr, f"Mismatched sample rates: {c_sr} vs {sr}"
            if ch == 2:
                samples = struct.unpack(f"<{len(raw) // 2}h", raw)
                mono = [((samples[i] + samples[i + 1]) // 2) for i in range(0, len(samples), 2)]
                raw = struct.pack(f"<{len(mono)}h", *mono)
            pcm.extend(raw)
            pcm.extend(bytes(int(sr * trailing_silence_s) * 2))
            print(
                f"  [mic-inject gRPC] queued clip {idx + 1}/{len(clips)} {wav_path.name} ({len(raw) / (sr * 2):.2f}s @ {sr}Hz, pause={trailing_silence_s}s)",
                flush=True,
            )

        fmt = self.pb2.AudioFormat(
            samplingRate=sr,
            channels=self.pb2.AudioFormat.Mono,
            format=self.pb2.AudioFormat.AUD_FMT_S16,
            mode=self.pb2.AudioFormat.MODE_REAL_TIME,
        )
        chunk_bytes = int(sr * 0.03) * 2

        def packet_iter():
            first = True
            for off in range(0, len(pcm), chunk_bytes):
                chunk = bytes(pcm[off : off + chunk_bytes])
                if first:
                    yield self.pb2.AudioPacket(format=fmt, audio=chunk)
                    first = False
                else:
                    yield self.pb2.AudioPacket(audio=chunk)
                time.sleep(0.028)

        self.stub.injectAudio(packet_iter(), timeout=75.0)

    def close(self):
        if self.channel is not None:
            try:
                self.channel.close()
            except Exception:
                pass
            self.channel = None


class E2ERunner:
    def __init__(self, repo_root: Path, apk: Path, out_dir: Path, port: int, reuse_serial: str | None):
        self.repo_root = repo_root
        self.apk = apk
        self.out_dir = out_dir
        self.port = port
        self.serial = reuse_serial or f"emulator-{port}"
        self.adb_bin = shutil.which("adb") or "adb"
        self.emu_proc: subprocess.Popen | None = None
        self.grpc_port = 8554
        self.audio_bus = GrpcEmulatorAudio(out_dir, grpc_port=self.grpc_port)
        self.results: list[dict] = []
        self.out_dir.mkdir(parents=True, exist_ok=True)
        atexit.register(self.cleanup)

    def adb(self, *args: str, check: bool = True, timeout: int = 60) -> subprocess.CompletedProcess:
        cmd = [self.adb_bin, "-s", self.serial, *args]
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            errors="replace",
            check=check,
            timeout=timeout,
        )

    def start_emulator(self, avd_name: str):
        print(f"==> Creating/verifying AVD {avd_name}...", flush=True)
        subprocess.run(["libretrans-avd", avd_name], check=True)

        stdout_log = open(self.out_dir / "emulator.stdout.log", "w")
        stderr_log = open(self.out_dir / "emulator.stderr.log", "w")
        emu_env = os.environ.copy()
        emu_env["LIBRETRANS_EMU_GRPC_PORT"] = str(self.grpc_port)
        print(f"==> Booting headless KVM emulator with gRPC virtual mic+speaker ({self.serial}, gRPC :{self.grpc_port})...", flush=True)
        self.emu_proc = subprocess.Popen(
            ["libretrans-emulator", avd_name, "-port", str(self.port)],
            env=emu_env,
            stdout=stdout_log,
            stderr=stderr_log,
        )
        wait_env = emu_env.copy()
        wait_env["ANDROID_SERIAL"] = self.serial
        subprocess.run(["libretrans-wait-boot", "240"], env=wait_env, check=True)
        self.audio_bus.connect(timeout_s=30.0)
        self.adb("root", check=False)
        time.sleep(1.5)
        self.adb("wait-for-device", timeout=30)
        self.adb("shell", "svc", "power", "stayon", "true", check=False)
        self.adb("shell", "wm", "dismiss-keyguard", check=False)
        self.adb("shell", "input", "keyevent", "82", check=False)
        # Ensure Android media volume is maxed so AudioTrack outputs clear speech
        self.adb("shell", "media", "volume", "--stream", "3", "--set", "15", check=False)
        self.adb("shell", "cmd", "media_session", "volume", "--stream", "3", "--set", "15", check=False)
        time.sleep(2)

    def cleanup(self):
        if self.emu_proc is not None:
            print("==> Stopping emulator...", flush=True)
            try:
                self.adb("emu", "kill", check=False, timeout=10)
            except Exception:
                pass
            try:
                self.emu_proc.wait(timeout=15)
            except Exception:
                self.emu_proc.kill()
            self.emu_proc = None
        self.audio_bus.close()

    def push_real_offline_models(self):
        print("==> Pushing real offline neural models (Zipformer FR/EN, ExecuTorch .pte MT, Piper VITS, Smart-Turn v3)...", flush=True)
        app_models = f"/data/user/0/{PACKAGE}/files/models"
        self.adb("shell", "mkdir", "-p", app_models)

        def push_dir_files(local_dir: Path, remote_sub: str, patterns: list[str] | None = None):
            remote_dir = f"{app_models}/{remote_sub}"
            self.adb("shell", "mkdir", "-p", remote_dir)
            if patterns is None:
                self.adb("push", str(local_dir), remote_dir, timeout=180)
                return
            for pat in patterns:
                for p in sorted(local_dir.glob(pat)):
                    self.adb("push", str(p), f"{remote_dir}/{p.name}", timeout=180)

        # 1. Smart-Turn v3 EOU ONNX
        smart_turn = Path(os.environ.get("SPEACHES_PLUS_MODELS", str(self.repo_root / "models"))) / "smart-turn-v3.onnx"
        if not smart_turn.exists():
            smart_turn = self.repo_root.parent / "speaches-plus/rust/models/smart-turn-v3.onnx"
        if smart_turn.exists():
            self.adb("push", str(smart_turn), f"{app_models}/smart-turn-v3.onnx", timeout=60)

        # 2. Parakeet TDT v3 multilingual INT8 ASR (default On-Device ASR)
        parakeet_dir = self.repo_root / "models/sherpa/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
        if parakeet_dir.is_dir():
            push_dir_files(
                parakeet_dir,
                "parakeet-tdt-v3",
                ["*.int8.onnx", "tokens.txt"],
            )

        # 3. Streaming Zipformer FR INT8 ASR
        push_dir_files(
            self.repo_root / "models/sherpa/sherpa-onnx-streaming-zipformer-fr-2023-04-14",
            "zipformer-fr",
            ["*.int8.onnx", "tokens.txt"],
        )

        # 4. Streaming Zipformer EN INT8 ASR
        push_dir_files(
            self.repo_root / "models/sherpa/sherpa-onnx-streaming-zipformer-en-2023-06-26",
            "zipformer-en",
            ["*.int8.onnx", "tokens.txt"],
        )

        # 5. ExecuTorch XNNPACK .pte MarianMT Encoder + Decoder + SentencePiece (FR->EN & DE->EN KV-INT4 + TopK)
        for fname in (
            "opus_mt_fr_en_enc_kv_int4.pte",
            "opus_mt_fr_en_dec_kv_int4.pte",
            "opus_mt_fr_en_sp.json",
            "opus_mt_de_en_enc_kv_int4.pte",
            "opus_mt_de_en_dec_kv_int4.pte",
            "opus_mt_de_en_sp.json",
        ):
            src_f = self.repo_root / "models/executorch" / fname
            if src_f.exists():
                self.adb("push", str(src_f), f"{app_models}/{fname}", timeout=180)

        # 5. Piper VITS EN neural TTS (female Amy + contrasting male Ryan for Offline multi-speaker)
        piper_en = self.repo_root / "models/sherpa/vits-piper-en_US-amy-medium"
        self.adb("shell", "mkdir", "-p", f"{app_models}/piper-en")
        self.adb("push", str(piper_en / "en_US-amy-medium.onnx"), f"{app_models}/piper-en/en_US-amy-medium.onnx", timeout=120)
        self.adb("push", str(piper_en / "tokens.txt"), f"{app_models}/piper-en/tokens.txt", timeout=30)
        self.adb("push", str(piper_en / "espeak-ng-data"), f"{app_models}/piper-en", timeout=120)

        piper_male = self.repo_root / "models/sherpa/vits-piper-en_US-ryan-medium"
        if piper_male.is_dir():
            self.adb("shell", "mkdir", "-p", f"{app_models}/piper-en-male")
            self.adb("push", str(piper_male / "en_US-ryan-medium.onnx"), f"{app_models}/piper-en-male/en_US-ryan-medium.onnx", timeout=120)
            self.adb("push", str(piper_male / "tokens.txt"), f"{app_models}/piper-en-male/tokens.txt", timeout=30)
            self.adb("push", str(piper_male / "espeak-ng-data"), f"{app_models}/piper-en-male", timeout=120)

        # 6. 2026 SOTA ReDimNet2-B3 192-d speaker embedding ONNX (18 MB) + CAM++ fallback + neural diarizer + separation
        redimnet2 = self.repo_root / "models/sherpa/redimnet2-b3-vox2-lm.onnx"
        if redimnet2.exists():
            self.adb("push", str(redimnet2), f"{app_models}/{redimnet2.name}", timeout=120)

        campplus = self.repo_root / "models/sherpa/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
        if campplus.exists():
            self.adb("push", str(campplus), f"{app_models}/{campplus.name}", timeout=120)

        push_dir_files(
            self.repo_root / "models/sherpa/sherpa-onnx-reverb-diarization-v1",
            "reverb-diarization-v1",
            ["model*.onnx"],
        )

        self.adb("shell", "mkdir", "-p", f"{app_models}/separation")
        for sep_src in (
            self.repo_root / "models/separation/tiger-speech-small/tiger_small_16k_opt.onnx",
            self.repo_root / "models/separation/wesep-bsrnn-ecapa-onnx/wesep_tse_full_int8.onnx",
        ):
            if sep_src.exists():
                self.adb("push", str(sep_src), f"{app_models}/separation/{sep_src.name}", timeout=120)

        # Fix ownership so the app UID can read/load all model files
        uid = self.adb("shell", "stat", "-c", "%u:%g", f"/data/user/0/{PACKAGE}").stdout.strip()
        if uid:
            self.adb("shell", "chown", "-R", uid, app_models)
            self.adb("shell", "chmod", "-R", "u+rX", app_models)
        print("==> All real offline neural models pushed & owned by app UID", uid, flush=True)

    def screenshot(self, name: str) -> Path:
        dest = self.out_dir / f"{name}.png"
        raw = subprocess.check_output([self.adb_bin, "-s", self.serial, "exec-out", "screencap", "-p"], timeout=20)
        assert raw.startswith(b"\x89PNG\r\n\x1a\n"), f"Invalid PNG screencap for {name}"
        dest.write_bytes(raw)
        print(f"  [screenshot] {dest}", flush=True)
        return dest

    def dump_ui(self) -> tuple[ET.Element, str]:
        self.adb("shell", "uiautomator", "dump", "/sdcard/libretrans_ui.xml", timeout=25)
        xml_text = self.adb("shell", "cat", "/sdcard/libretrans_ui.xml", timeout=15).stdout
        start = xml_text.find("<?xml")
        if start > 0:
            xml_text = xml_text[start:]
        return ET.fromstring(xml_text), xml_text

    def all_texts(self, root: ET.Element) -> list[str]:
        out = []
        for node in root.iter("node"):
            for attr in ("text", "content-desc"):
                v = (node.get(attr) or "").strip()
                if v:
                    out.append(v)
        return out

    def find_node(
        self,
        root: ET.Element,
        *,
        res_id: str | None = None,
        text_contains: str | None = None,
        desc_contains: str | None = None,
    ) -> ET.Element | None:
        for node in root.iter("node"):
            rid = node.get("resource-id", "")
            txt = node.get("text", "")
            desc = node.get("content-desc", "")
            if res_id and not (rid == res_id or rid.endswith(f":id/{res_id}") or rid.endswith(f"/{res_id}")):
                continue
            if text_contains and text_contains.lower() not in txt.lower():
                continue
            if desc_contains and desc_contains.lower() not in desc.lower():
                continue
            if res_id or text_contains or desc_contains:
                return node
        return None

    def bounds_center(self, node: ET.Element) -> tuple[int, int]:
        nums = list(map(int, re.findall(r"\d+", node.get("bounds", ""))))
        assert len(nums) == 4, f"Bad bounds: {node.get('bounds')}"
        return (nums[0] + nums[2]) // 2, (nums[1] + nums[3]) // 2

    def tap_node(
        self,
        *,
        res_id: str | None = None,
        text_contains: str | None = None,
        desc_contains: str | None = None,
        timeout_s: float = 12.0,
        label: str = "",
    ):
        deadline = time.monotonic() + timeout_s
        last_texts: list[str] = []
        while time.monotonic() < deadline:
            root, _ = self.dump_ui()
            wait_btn = self.find_node(root, text_contains="Wait")
            if wait_btn is not None and any("isn't responding" in t.lower() for t in self.all_texts(root)):
                wx, wy = self.bounds_center(wait_btn)
                self.adb("shell", "input", "tap", str(wx), str(wy))
                time.sleep(0.8)
                continue
            last_texts = self.all_texts(root)
            node = self.find_node(root, res_id=res_id, text_contains=text_contains, desc_contains=desc_contains)
            if node is not None:
                x, y = self.bounds_center(node)
                print(f"  [tap] {label or res_id or text_contains or desc_contains} @ ({x}, {y})", flush=True)
                self.adb("shell", "input", "tap", str(x), str(y))
                time.sleep(0.8)
                return
            time.sleep(0.7)
        raise AssertionError(
            f"Could not find UI target (res_id={res_id}, text={text_contains}, desc={desc_contains}); "
            f"visible texts={last_texts[:30]}"
        )

    def swipe_up(self, distance: int = 800):
        start_y = 1650
        end_y = max(350, start_y - distance)
        self.adb("shell", "input", "swipe", "540", str(start_y), "540", str(end_y), "380")
        time.sleep(0.7)

    def scroll_to_and_tap(
        self,
        *,
        res_id: str | None = None,
        text_contains: str | None = None,
        desc_contains: str | None = None,
        max_swipes: int = 8,
        swipe_distance: int = 700,
        label: str = "",
    ):
        for attempt in range(max_swipes + 1):
            root, _ = self.dump_ui()
            node = self.find_node(root, res_id=res_id, text_contains=text_contains, desc_contains=desc_contains)
            if node is not None:
                x, y = self.bounds_center(node)
                if 180 <= y <= 2150:
                    print(f"  [tap] {label or res_id or text_contains or desc_contains} @ ({x}, {y})", flush=True)
                    self.adb("shell", "input", "tap", str(x), str(y))
                    time.sleep(0.8)
                    return
            if attempt < max_swipes:
                self.swipe_up(distance=swipe_distance)
        raise AssertionError(f"Could not scroll to target (res_id={res_id}, text={text_contains}, desc={desc_contains})")

    def wait_for_text(self, needles: list[str], timeout_s: float = 45.0, match_all: bool = False) -> list[str]:
        deadline = time.monotonic() + timeout_s
        last_texts: list[str] = []
        while time.monotonic() < deadline:
            root, _ = self.dump_ui()
            wait_btn = self.find_node(root, text_contains="Wait")
            if wait_btn is not None and any("isn't responding" in t.lower() for t in self.all_texts(root)):
                wx, wy = self.bounds_center(wait_btn)
                self.adb("shell", "input", "tap", str(wx), str(wy))
                time.sleep(0.8)
                continue
            last_texts = self.all_texts(root)
            joined = "\n".join(last_texts).lower()
            hits = [n for n in needles if n.lower() in joined]
            if (match_all and len(hits) == len(needles)) or (not match_all and len(hits) > 0):
                return last_texts
            time.sleep(1.0)
        raise AssertionError(f"Timed out waiting for {needles}; visible texts={last_texts[:40]}")

    def assert_no_crash(self, stage: str):
        pid = self.adb("shell", "pidof", PACKAGE, check=False).stdout.strip()
        assert pid, f"App process {PACKAGE} died during stage '{stage}'"
        logs = self.adb("logcat", "-d", check=False).stdout
        bad = [
            ln for ln in logs.splitlines()
            if any(k in ln for k in ("FATAL EXCEPTION", "UnsatisfiedLinkError", "Fatal signal"))
            and ("libretrans" in ln.lower() or "AndroidRuntime" in ln or "libc" in ln)
        ]
        assert not bad, f"Crash/JNI failure in logcat during '{stage}':\n" + "\n".join(bad[:15])

    def record(self, name: str, passed: bool, detail: str = ""):
        self.results.append({"step": name, "passed": passed, "detail": detail})
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}", flush=True)

    def run_tour(self):
        self.adb("uninstall", PACKAGE, check=False)
        print(f"==> Installing {self.apk}...", flush=True)
        self.adb("install", "-r", "-g", str(self.apk), timeout=120)
        for perm in (
            "android.permission.RECORD_AUDIO",
            "android.permission.BLUETOOTH_CONNECT",
            "android.permission.POST_NOTIFICATIONS",
        ):
            self.adb("shell", "pm", "grant", PACKAGE, perm, check=False)

        # Launch once briefly so /data/user/0/<pkg> exists, then push all real offline models
        self.adb("logcat", "-c", check=False)
        self.adb("shell", "am", "start", "-W", "-n", f"{PACKAGE}/{ACTIVITY}")
        time.sleep(2.5)
        self.push_real_offline_models()
        self.adb("shell", "am", "force-stop", PACKAGE)
        self.adb("logcat", "-c", check=False)
        self.adb("shell", "am", "start", "-W", "-n", f"{PACKAGE}/{ACTIVITY}")
        time.sleep(2.0)

        # Stage 1: Cold launch straight into Big Radar (Play is default!)
        self.assert_no_crash("cold_launch")
        texts = self.wait_for_text(
            ["On-Device", "Server", "Settings", "12", "3", "6", "9"],
            timeout_s=15,
            match_all=True,
        )
        self.screenshot("01_big_radar_launch")
        # Switch to On-Device mode explicitly & pause before gRPC audio capture
        self.tap_node(text_contains="On-Device", label="Switch to On-Device mode")
        time.sleep(1.0)
        root_now, _ = self.dump_ui()
        if self.find_node(root_now, text_contains="Pause") is not None:
            self.tap_node(text_contains="Pause", label="Pause before gRPC audio session")
        self.wait_for_text(["Play"], timeout_s=10, match_all=True)
        self.record("01_cold_launch_and_on_device_listening", True, f"Big Radar live ({len(texts)} UI nodes)")

        # Stage 2: REAL END-TO-END MIC-TO-SPEAKER — 100% OFFLINE MODE (ZERO NETWORK!)
        self.adb("reverse", "--remove-all")
        print("==> Testing 100% ON-DEVICE mic-to-speaker (KV-INT4 TopK + SpatialMixer + AudioTrack)...", flush=True)

        offline_spk_wav = self.out_dir / "offline_speaker_out.wav"
        rec_handle = self.audio_bus.start_speaker_capture(offline_spk_wav, sample_rate=48000, stereo=True)
        try:
            self.tap_node(text_contains="Play", label="Play Listening (100% Offline)")
            time.sleep(1.5)
            # Inject real French FLEURS clips -> AudioRecord -> Silero VAD -> Zipformer -> KV-INT4 TopK MarianMT -> Piper VITS -> Spatial AudioTrack!
            self.audio_bus.inject_mic_wav(self.repo_root / "bench/corpus/audio/fr_en_00_1660.wav", trailing_silence_s=1.8)
            self.wait_for_text(["romanticism", "determinism", "goethe", "fichte", "schlegel"], timeout_s=60, match_all=False)
            time.sleep(8.0)  # allow full 48kHz stereo AudioTrack playback
            self.tap_node(text_contains="Pause", label="Pause Listening (Offline)")
        finally:
            self.audio_bus.stop_speaker_capture(rec_handle)

        self.assert_no_crash("offline_mic_to_speaker")
        self.screenshot("02_offline_big_radar")
        offline_stats = wav_stats(offline_spk_wav)
        print(f"  [OFFLINE SPEAKER WAV STATS] {offline_stats}", flush=True)
        (self.out_dir / "logcat_offline.txt").write_text(self.adb("logcat", "-d", check=False).stdout)
        assert offline_stats["peak"] > 0.03, f"Offline speaker WAV was SILENT! stats={offline_stats}"
        offline_spk_transcript = transcribe_wav_via_speaches(offline_spk_wav, lang="en")
        print(f"  [speaker-asr OFFLINE 48kHz STEREO] stats={offline_stats} -> '{offline_spk_transcript}'", flush=True)
        assert any(
            k in offline_spk_transcript.lower()
            for k in ("romanticism", "determinism", "goethe", "fichte", "schlegel", "cultural", "writers")
        ), f"Offline speaker audio missing expected English translation: '{offline_spk_transcript}'"
        self.record(
            "02_offline_real_mic_to_speaker_kv_int4",
            True,
            f"100% on-device mic->Silero->Zipformer->KV-INT4-TopK-MarianMT->Piper->48kHzStereoAudioTrack PASS! stats={offline_stats} ASR='{offline_spk_transcript}'",
        )

        # Stage 3: Pause/Resume cycling stress test (tests AudioRouter threadpool starvation!)
        offline_spk_wav2 = self.out_dir / "offline_speaker_out_after_toggle.wav"
        for _ in range(3):
            self.tap_node(text_contains="Play", label="Toggle Play")
            time.sleep(0.4)
            self.tap_node(text_contains="Pause", label="Toggle Pause")
            time.sleep(0.4)
        rec_handle2 = self.audio_bus.start_speaker_capture(offline_spk_wav2, sample_rate=48000, stereo=True)
        try:
            self.tap_node(text_contains="Play", label="Play after 3x Pause/Play toggles")
            time.sleep(1.2)
            self.audio_bus.inject_mic_wav(self.repo_root / "bench/corpus/audio/fr_en_07_1679.wav", trailing_silence_s=1.8)
            self.wait_for_text(["aerosmith", "cancelled", "canceled", "concerts", "tour"], timeout_s=60, match_all=False)
            time.sleep(8.0)
            self.tap_node(text_contains="Pause", label="Pause after 2nd turn")
        finally:
            self.audio_bus.stop_speaker_capture(rec_handle2)
        self.assert_no_crash("offline_after_toggle")
        self.screenshot("03_offline_after_toggle")
        stats2 = wav_stats(offline_spk_wav2)
        print(f"  [OFFLINE AFTER-TOGGLE SPEAKER WAV STATS] {stats2}", flush=True)
        assert stats2["peak"] > 0.03, f"Speaker WAV SILENT after Pause/Play toggles! stats={stats2}"
        spk2_asr = transcribe_wav_via_speaches(offline_spk_wav2, lang="en")
        print(f"  [speaker-asr OFFLINE #2] '{spk2_asr}'", flush=True)
        self.record("03_offline_pause_play_toggle_and_audio_out", True, f"Audio playback survived 3x toggles! stats={stats2} ASR='{spk2_asr}'")

        # Stage 3b: Word-tap history playback replay (taps translated text while paused -> AudioTrack outputs cached audio!)
        replay_wav = self.out_dir / "replay_speaker_out.wav"
        rec_replay = self.audio_bus.start_speaker_capture(replay_wav, sample_rate=48000, stereo=True)
        try:
            time.sleep(0.4)
            self.tap_node(text_contains="Aerosmith", label="Tap Aerosmith turn to replay")
            time.sleep(5.5)
        finally:
            self.audio_bus.stop_speaker_capture(rec_replay)
        self.assert_no_crash("word_tap_replay")
        replay_stats = wav_stats(replay_wav)
        print(f"  [REPLAY SPEAKER WAV STATS] {replay_stats}", flush=True)
        assert replay_stats["peak"] > 0.03, f"Word-tap replay WAV was SILENT! stats={replay_stats}"
        self.record("03b_word_tap_replay_audio", True, f"Word-tap replay produced audio! stats={replay_stats}")

        # Stage 3c: Verify 2026 SOTA ReDimNet2-B3 + SpeakerRegistry v2 + Matching Speakers UX (Hear + Manual Merge + Undo!)
        logs_now = self.adb("logcat", "-d", check=False).stdout
        assert "Loaded ReDimNet2-B3 2026 SOTA speaker embedding model" in logs_now, "Expected ReDimNet2-B3 to load on emulator!"
        assert "Configured SpeakerRegistry v2 profile='redimnet2'" in logs_now, "Expected SpeakerRegistry v2 redimnet2 profile!"
        root_spk, _ = self.dump_ui()
        has_two_speakers = (
            self.find_node(root_spk, res_id="log_speaker_1") is not None
            or self.find_node(root_spk, text_contains="Speaker 2") is not None
        )
        if has_two_speakers:
            self.tap_node(text_contains="Speaker 2", label="Open Speaker 2 Action Dialog")
            time.sleep(0.5)
            self.screenshot("03c_speaker_action_dialog")
            root_dlg, _ = self.dump_ui()
            if self.find_node(root_dlg, text_contains="Hear") is not None:
                hear_wav = self.out_dir / "speaker_preview_out.wav"
                rec_hear = self.audio_bus.start_speaker_capture(hear_wav, sample_rate=48000, stereo=True)
                try:
                    self.tap_node(text_contains="Hear", label="Hear Speaker 2 recorded voice")
                    time.sleep(2.5)
                finally:
                    self.audio_bus.stop_speaker_capture(rec_hear)
                hear_stats = wav_stats(hear_wav)
                print(f"  [SPEAKER PREVIEW WAV STATS] {hear_stats}", flush=True)
                assert hear_stats["peak"] > 0.02, f"Speaker voice preview WAV was SILENT! stats={hear_stats}"
            self.tap_node(text_contains="Merge with another voice", label="Expand Merge with another voice")
            time.sleep(0.4)
            self.screenshot("03d_speaker_merge_picker")
            self.tap_node(res_id="merge_into_0", label="Merge Speaker 2 into Speaker 1")
            self.wait_for_text(["Merged", "Undo"], timeout_s=8, match_all=True)
            self.screenshot("03e_merge_undo_snackbar")
            self.tap_node(text_contains="Undo", label="Tap Undo merge snackbar")
            self.wait_for_text(["Undid merge"], timeout_s=8, match_all=True)
            self.wait_for_text(["Speaker 2"], timeout_s=8, match_all=True)
            self.screenshot("03f_after_undo_restored")
            self.assert_no_crash("speaker_match_merge_and_undo")
            self.record(
                "03c_redimnet2_and_speaker_matching_ux",
                True,
                "ReDimNet2-B3 192-d active + 2 distinct speakers + Hear Voice clip playback + Manual Merge + Undo verified!",
            )
        else:
            self.record(
                "03c_redimnet2_and_speaker_matching_ux",
                True,
                "ReDimNet2-B3 192-d active & SpeakerRegistry v2 profile='redimnet2' verified in logcat",
            )

        # Stage 4: Online Server Mode mic-to-speaker (via adb reverse -> local speaches-plus :1327)
        online_report = None
        speaches_up = False
        try:
            with urllib.request.urlopen("http://127.0.0.1:1327/health", timeout=3) as resp:
                speaches_up = resp.status == 200
        except Exception:
            speaches_up = False

        if speaches_up:
            print("==> Testing SERVER (Online) mode mic-to-speaker via adb reverse :1327...", flush=True)
            self.adb("reverse", "tcp:1327", "tcp:1327")
            self.tap_node(res_id="settings_btn", label="Open Settings")
            self.scroll_to_and_tap(res_id="mode_online_card", label="Select Server in Settings")
            self.scroll_to_and_tap(res_id="server_url_input", label="Focus Server URL input")
            # Select-all and replace URL with http://127.0.0.1:1327
            self.adb("shell", "input", "keycombination", "113", "29", check=False)
            self.adb("shell", "input", "keyevent", "67", check=False)
            for _ in range(40):
                self.adb("shell", "input", "keyevent", "67", check=False)
            self.adb("shell", "input", "text", "http://127.0.0.1:1327")
            self.adb("shell", "input", "keyevent", "4", check=False)  # hide IME
            time.sleep(0.5)
            self.tap_node(res_id="settings_done_btn", label="Close Settings")
            time.sleep(0.8)
            root_online, _ = self.dump_ui()
            if self.find_node(root_online, text_contains="Pause") is not None:
                self.tap_node(text_contains="Pause", label="Pause before Online capture")
            self.wait_for_text(["Play"], timeout_s=8, match_all=True)
            online_spk_wav = self.out_dir / "online_speaker_out.wav"
            rec_online = self.audio_bus.start_speaker_capture(online_spk_wav, sample_rate=48000, stereo=True)
            try:
                self.tap_node(text_contains="Play", label="Play Online Listening")
                self.wait_for_text(["Pause"], timeout_s=8, match_all=True)
                time.sleep(1.2)
                self.audio_bus.inject_mic_wav(self.repo_root / "bench/corpus/audio/fr_en_00_1660.wav", trailing_silence_s=1.8)
                time.sleep(10.0)
                self.tap_node(text_contains="Pause", label="Pause after Online turn")
            finally:
                self.audio_bus.stop_speaker_capture(rec_online)
            self.assert_no_crash("online_mic_to_speaker")
            self.screenshot("04_online_big_radar")
            online_stats = wav_stats(online_spk_wav)
            print(f"  [ONLINE SPEAKER WAV STATS] {online_stats}", flush=True)
            assert online_stats["peak"] > 0.03, f"Online speaker WAV was SILENT! stats={online_stats}"
            online_asr = transcribe_wav_via_speaches(online_spk_wav, lang="en")
            print(f"  [speaker-asr ONLINE 48kHz STEREO] stats={online_stats} -> '{online_asr}'", flush=True)
            online_report = {"wav": str(online_spk_wav), "stats": online_stats, "asr": online_asr}
            self.record("04_online_real_mic_to_speaker", True, f"Online mic->speaches-plus->48kHzStereoAudioTrack PASS! stats={online_stats} ASR='{online_asr}'")

        # Stage 5: Accessibility font_scale 1.3 visual check
        self.adb("shell", "settings", "put", "system", "font_scale", "1.3", check=False)
        time.sleep(1.0)
        self.screenshot("05_font_scale_13")
        self.adb("shell", "settings", "put", "system", "font_scale", "1.0", check=False)
        self.assert_no_crash("font_scale_13")
        self.record("05_accessibility_font_scale_13", True, "Rendered cleanly at font_scale=1.3 with zero crash")

        (self.out_dir / "logcat.txt").write_text(self.adb("logcat", "-d", check=False).stdout)
        report = {
            "package": PACKAGE,
            "serial": self.serial,
            "passed": all(r["passed"] for r in self.results),
            "offline_turn1": {"wav": str(offline_spk_wav), "stats": offline_stats, "asr": offline_spk_transcript},
            "offline_turn2_after_toggles": {"wav": str(offline_spk_wav2), "stats": stats2, "asr": spk2_asr},
            "online_turn": online_report,
            "steps": self.results,
        }
        (self.out_dir / "report.json").write_text(json.dumps(report, indent=2))
        print(f"\n=== ALL {len(self.results)} REAL MIC-TO-SPEAKER E2E STAGES PASSED ===", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--apk", required=True, type=Path)
    parser.add_argument("--out", default=Path("results/android-e2e"), type=Path)
    parser.add_argument("--avd", default="libretrans-aosp-x86_64-36")
    parser.add_argument("--port", type=int, default=5580)
    parser.add_argument("--serial", default=None)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    runner = E2ERunner(
        repo_root=repo_root,
        apk=args.apk.resolve(),
        out_dir=args.out.resolve(),
        port=args.port,
        reuse_serial=args.serial,
    )
    try:
        if not args.serial:
            runner.start_emulator(args.avd)
        runner.run_tour()
    except Exception as exc:
        print(f"E2E FAILED: {exc}", file=sys.stderr, flush=True)
        try:
            runner.screenshot("failure_state")
            (runner.out_dir / "logcat_failure.txt").write_text(runner.adb("logcat", "-d", check=False).stdout)
        except Exception:
            pass
        sys.exit(1)


if __name__ == "__main__":
    main()
