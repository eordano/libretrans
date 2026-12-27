#!/usr/bin/env python3
"""Comprehensive multi-voice headless KVM emulator E2E test suite for libretrans Android.

Stress-tests all multi-voice, speaker-matching, zero-gap diarization, simultaneous overlap,
and spatial audio behaviors with real FLEURS human speech on a pure-AOSP KVM emulator:

  Scenario 1: 3-Speaker Conversation + Spatial Seating (Left / Right / Center) + Return Re-Match
    - Speaker A (fr_en_00) -> Speaker B (fr_en_07) -> Speaker C (fr_en_05) -> Speaker A returning (fr_en_06)
    - Verifies 3 distinct speakers (Speaker 1, 2, 3), Speaker A returning re-matches Speaker 1
      (NOT Speaker 4), and opposite stereo ILD (+dB Left vs -dB Right vs ~0dB Center) in 48 kHz capture.
  Scenario 2: Zero-Gap Continuous Speaker Switch (0 ms pause between two real speakers)
    - Concatenates Speaker B (~3.0s) + Speaker C (~3.2s) with 0 ms silence gap in one burst.
    - Verifies neural diarization splits into separate speaker turns without dropping either speaker.
  Scenario 3: Simultaneous 2-Speaker Overlap Mixture (0 dB SIR, 0.35s stagger)
    - Mixes Speaker B + Speaker C overlapping simultaneously and injects in one burst.
    - Verifies overlap separation (TIGER / WeSep TSE / MossFormer2 via LibreTransSep) and zero crash.
  Scenario 4: Speaker Matching UX Full Flow
    - Tap conversation-log speaker chip -> verify SpeakerRenameDialog shows Hear,
      Merge with another voice, Reassign only this line, Forget this voice.
    - Tap Hear -> verify real audible voice preview playback (peak > 0.02).
    - Reassign only this line -> Move line to another speaker -> Split into a new speaker.
    - Merge with another voice -> verify 'Merged ...' + 'Undo' snackbar cleanly above nav bar ->
      tap Undo -> verify 'Undid merge' restores the speaker.
    - Forget this voice -> verify 'Forgot ...' removes the speaker cleanly.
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


# ---------------------------------------------------------------------------
# Pure-stdlib 16 kHz WAV fixture builder (no numpy required inside nix android shell)
# ---------------------------------------------------------------------------

def _read_wav_float(path: Path) -> tuple[int, list[float]]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    assert sw == 2, f"Expected 16-bit PCM WAV for {path}, got sampwidth={sw}"
    ints = struct.unpack(f"<{len(raw) // 2}h", raw)
    if ch == 2:
        floats = [((ints[i] + ints[i + 1]) * 0.5) / 32768.0 for i in range(0, len(ints), 2)]
    else:
        floats = [s / 32768.0 for s in ints]
    return sr, floats


def _write_wav_float(path: Path, sr: int, samples: list[float]):
    path.parent.mkdir(parents=True, exist_ok=True)
    ints = [max(-32767, min(32767, int(round(s * 32767.0)))) for s in samples]
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{len(ints)}h", *ints))


def _trim_and_normalize(samples: list[float], sr: int, target_rms: float = 0.065) -> list[float]:
    if not samples:
        return samples
    global_rms = math.sqrt(sum(v * v for v in samples) / len(samples))
    thr = max(0.002, global_rms * 0.35)
    win = int(sr * 0.02)
    first_idx = None
    last_idx = None
    for idx, off in enumerate(range(0, len(samples) - win + 1, win)):
        w_rms = math.sqrt(sum(v * v for v in samples[off : off + win]) / win)
        if w_rms > thr:
            if first_idx is None:
                first_idx = idx
            last_idx = idx
    if first_idx is not None and last_idx is not None:
        s = max(0, first_idx * win)
        e = min(len(samples), (last_idx + 1) * win)
        trimmed = samples[s:e]
    else:
        trimmed = list(samples)
    rms = math.sqrt(sum(v * v for v in trimmed) / max(1, len(trimmed)))
    gain = (target_rms / rms) if rms > 1e-6 else 1.0
    out = [max(-0.95, min(0.95, v * gain)) for v in trimmed]
    return out


def build_multivoice_fixtures(repo_root: Path) -> dict[str, Path]:
    """Build deterministic 16 kHz mono French human-speech fixtures under bench/e2e_multivoice/."""
    corpus = repo_root / "bench/corpus/audio"
    out_dir = repo_root / "bench/e2e_multivoice"
    out_dir.mkdir(parents=True, exist_ok=True)

    sr_a1, a1_raw = _read_wav_float(corpus / "fr_en_00_1660.wav")
    sr_b, b_raw = _read_wav_float(corpus / "fr_en_07_1679.wav")
    sr_c, c_raw = _read_wav_float(corpus / "fr_en_05_1676.wav")
    sr_a2, a2_raw = _read_wav_float(corpus / "fr_en_06_1677.wav")
    assert sr_a1 == sr_b == sr_c == sr_a2 == 16000, "All FLEURS clips must be 16 kHz"
    sr = 16000

    # Gently trimmed + RMS-normalized single-speaker utterances (40 ms pad on ends for clean VAD onset)
    pad = [0.0] * int(sr * 0.04)
    spk1_turn1 = _trim_and_normalize(a1_raw, sr, target_rms=0.065)
    spk2_turn2 = _trim_and_normalize(b_raw, sr, target_rms=0.065)
    spk3_turn3 = _trim_and_normalize(c_raw, sr, target_rms=0.065)
    spk1_turn4 = _trim_and_normalize(a2_raw, sr, target_rms=0.065)

    p_spk1_t1 = out_dir / "spk1_turn1_fr.wav"
    p_spk2_t2 = out_dir / "spk2_turn2_fr.wav"
    p_spk3_t3 = out_dir / "spk3_turn3_fr.wav"
    p_spk1_t4 = out_dir / "spk1_turn4_return_fr.wav"
    _write_wav_float(p_spk1_t1, sr, pad + spk1_turn1 + pad)
    _write_wav_float(p_spk2_t2, sr, pad + spk2_turn2 + pad)
    _write_wav_float(p_spk3_t3, sr, pad + spk3_turn3 + pad)
    _write_wav_float(p_spk1_t4, sr, pad + spk1_turn4 + pad)

    # Zero-gap continuous speaker switch: 0 ms pause between Speaker B (~3.0s) and Speaker C (~3.2s)
    zg_part1 = spk2_turn2[: int(sr * 3.0)]
    zg_part2 = spk3_turn3[: int(sr * 3.2)]
    p_zero_gap = out_dir / "zero_gap_fr.wav"
    _write_wav_float(p_zero_gap, sr, zg_part1 + zg_part2)

    # Simultaneous 2-speaker overlap mixture: Speaker B + Speaker C at 0 dB SIR, 0.35s stagger
    stagger = int(sr * 0.35)
    ov_s1 = spk2_turn2[: int(sr * 3.0)]
    ov_s2 = spk3_turn3[: int(sr * 3.5)]
    ov_len = max(len(ov_s1), stagger + len(ov_s2))
    ov_mix = [0.0] * ov_len
    for i, v in enumerate(ov_s1):
        ov_mix[i] += v
    for i, v in enumerate(ov_s2):
        ov_mix[stagger + i] += v
    peak = max((abs(v) for v in ov_mix), default=1.0)
    scale = min(0.75, 0.88 / max(peak, 1e-6))
    ov_mix = [max(-0.95, min(0.95, v * scale)) for v in ov_mix]
    p_overlap = out_dir / "overlap_2spk.wav"
    _write_wav_float(p_overlap, sr, ov_mix)

    fixtures = {
        "spk1_turn1": p_spk1_t1,
        "spk2_turn2": p_spk2_t2,
        "spk3_turn3": p_spk3_t3,
        "spk1_turn4_return": p_spk1_t4,
        "zero_gap": p_zero_gap,
        "overlap_2spk": p_overlap,
    }
    print("==> Built deterministic multi-voice fixtures in bench/e2e_multivoice/:", flush=True)
    for k, p in fixtures.items():
        st = wav_stats(p)
        print(f"    {k:20s} -> {p.name:28s} dur={st['duration_s']:5.2f}s rms={st['rms']:.4f} peak={st['peak']:.4f}", flush=True)
    return fixtures


# ---------------------------------------------------------------------------
# Audio analysis & optional Speaches transcription
# ---------------------------------------------------------------------------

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
            "mean_active_ild_db": 0.0,
            "active_windows": 0,
        }
    samples = struct.unpack(f"<{len(raw) // 2}h", raw)
    peak = max(abs(s) for s in samples) / 32768.0
    rms = math.sqrt(sum((s / 32768.0) ** 2 for s in samples) / len(samples))
    max_left_ild_db = 0.0
    min_right_ild_db = 0.0
    mean_active_ild_db = 0.0
    active_windows = 0
    if ch == 2:
        win = max(1, sr // 2)  # 0.5s windows
        total_el = 0.0
        total_er = 0.0
        for start in range(0, max(1, nframes - win + 1), max(1, win // 2)):
            end = min(nframes, start + win)
            el = 0.0
            er = 0.0
            for f in range(start, end):
                l = samples[f * 2] / 32768.0
                r = samples[f * 2 + 1] / 32768.0
                el += l * l
                er += r * r
            n_win = max(1, end - start)
            if (el + er) / (2 * n_win) > 0.0005:
                active_windows += 1
                total_el += el
                total_er += er
                ild = 10.0 * math.log10((el + 1e-9) / (er + 1e-9))
                if ild > max_left_ild_db:
                    max_left_ild_db = ild
                if ild < min_right_ild_db:
                    min_right_ild_db = ild
        if active_windows > 0:
            mean_active_ild_db = 10.0 * math.log10((total_el + 1e-9) / (total_er + 1e-9))
    return {
        "sample_rate": sr,
        "channels": ch,
        "duration_s": round(nframes / sr, 2),
        "rms": round(rms, 4),
        "peak": round(peak, 4),
        "max_left_ild_db": round(max_left_ild_db, 2),
        "min_right_ild_db": round(min_right_ild_db, 2),
        "mean_active_ild_db": round(mean_active_ild_db, 2),
        "active_windows": active_windows,
    }


def transcribe_wav_via_speaches(wav_path: Path, lang: str = "en") -> str:
    try:
        with urllib.request.urlopen("http://127.0.0.1:1327/health", timeout=2) as resp:
            if resp.status != 200:
                return ""
    except Exception:
        return ""
    with wave.open(str(wav_path), "rb") as wf:
        sr, ch, sw, n = wf.getframerate(), wf.getnchannels(), wf.getsampwidth(), wf.getnframes()
        raw = wf.readframes(n)
    if n == 0 or sw != 2:
        return ""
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
    boundary = "----LibreTransMultiVoiceBoundary7MA4YWxkTrZu0gW"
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
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            raw_txt = resp.read().decode("utf-8").strip()
        if raw_txt.startswith("{"):
            return json.loads(raw_txt).get("text", "").strip()
        return raw_txt
    except Exception as exc:
        print(f"  [speaker-asr warning] {exc}", flush=True)
        return ""


# ---------------------------------------------------------------------------
# Official Android Emulator gRPC Audio Bridge
# ---------------------------------------------------------------------------

class GrpcEmulatorAudio:
    """Android Emulator gRPC audio bridge (injectAudio -> virtual mic, streamAudio <- virtual speaker)."""

    def __init__(self, work_dir: Path, grpc_port: int = 8556):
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

    def inject_mic_wav(self, wav_path: Path, trailing_silence_s: float = 1.8):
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
                f"  [mic-inject gRPC] queued clip {idx + 1}/{len(clips)} {wav_path.name} "
                f"({len(raw) / (sr * 2):.2f}s @ {sr}Hz, pause={trailing_silence_s}s)",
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

        self.stub.injectAudio(packet_iter(), timeout=90.0)

    def close(self):
        if self.channel is not None:
            try:
                self.channel.close()
            except Exception:
                pass
            self.channel = None


# ---------------------------------------------------------------------------
# Logcat parsers
# ---------------------------------------------------------------------------

RE_SPEAKER_ASSIGN = re.compile(
    r"Assigned\s+(?P<label>.+?)\s+\("
    r"passerBy=(?P<passer>\w+),\s*"
    r"isNew=(?P<is_new>\w+),\s*"
    r"cos=(?P<cos>-?[0-9.]+),\s*"
    r"seat=(?P<seat>\S+)\s+(?P<az>-?[0-9.]+)°,\s*"
    r"f0=(?P<f0>-?[0-9.]+)Hz,\s*"
    r"voiceSlot=(?P<slot>\d+)\)"
)

RE_SEP_LOG = re.compile(
    r"LibreTransSep\s*:\s*(?P<msg>.+)"
)

RE_DIAR_LOG = re.compile(
    r"LibreTransDiarize\s*:\s*(?P<msg>.+)"
)


def parse_speaker_assignments(log_text: str) -> list[dict]:
    out = []
    for ln in log_text.splitlines():
        m = RE_SPEAKER_ASSIGN.search(ln)
        if m:
            out.append(
                {
                    "label": m.group("label").strip(),
                    "passer_by": m.group("passer") == "true",
                    "is_new": m.group("is_new") == "true",
                    "cos": float(m.group("cos")),
                    "seat": m.group("seat"),
                    "azimuth_deg": float(m.group("az")),
                    "f0_hz": float(m.group("f0")),
                    "voice_slot": int(m.group("slot")),
                }
            )
    return out


def parse_tag_messages(log_text: str, pattern: re.Pattern) -> list[str]:
    out = []
    for ln in log_text.splitlines():
        m = pattern.search(ln)
        if m:
            out.append(m.group("msg").strip())
    return out


# ---------------------------------------------------------------------------
# Multi-Voice E2E Runner
# ---------------------------------------------------------------------------

class MultiVoiceE2ERunner:
    def __init__(
        self,
        repo_root: Path,
        apk: Path,
        out_dir: Path,
        port: int,
        grpc_port: int,
        reuse_serial: str | None,
    ):
        self.repo_root = repo_root
        self.apk = apk
        self.out_dir = out_dir
        self.port = port
        self.grpc_port = grpc_port
        self.serial = reuse_serial or f"emulator-{port}"
        self.adb_bin = shutil.which("adb") or "adb"
        self.emu_proc: subprocess.Popen | None = None
        self.audio_bus = GrpcEmulatorAudio(out_dir, grpc_port=self.grpc_port)
        self.results: list[dict] = []
        self.metrics: dict = {}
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
        print(
            f"==> Booting headless KVM emulator ({self.serial}, gRPC :{self.grpc_port})...",
            flush=True,
        )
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
        self.adb("shell", "media", "volume", "--stream", "3", "--set", "15", check=False)
        self.adb("shell", "cmd", "media_session", "volume", "--stream", "3", "--set", "15", check=False)
        time.sleep(2.0)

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
        print("==> Pushing real offline neural models (ASR, MT, Piper Amy+Ryan, ReDimNet2, CAM++, Reverb Diarizer, TIGER, WeSep TSE)...", flush=True)
        app_models = f"/data/user/0/{PACKAGE}/files/models"
        self.adb("shell", "mkdir", "-p", app_models)

        def push_dir_files(local_dir: Path, remote_sub: str, patterns: list[str] | None = None):
            if not local_dir.is_dir():
                return
            remote_dir = f"{app_models}/{remote_sub}"
            self.adb("shell", "mkdir", "-p", remote_dir)
            if patterns is None:
                self.adb("push", str(local_dir), remote_dir, timeout=180)
                return
            for pat in patterns:
                for p in sorted(local_dir.glob(pat)):
                    self.adb("push", str(p), f"{remote_dir}/{p.name}", timeout=180)

        smart_turn = Path(os.environ.get("SPEACHES_PLUS_MODELS", str(self.repo_root / "models"))) / "smart-turn-v3.onnx"
        if not smart_turn.exists():
            smart_turn = self.repo_root.parent / "speaches-plus/rust/models/smart-turn-v3.onnx"
        if smart_turn.exists():
            self.adb("push", str(smart_turn), f"{app_models}/smart-turn-v3.onnx", timeout=60)

        push_dir_files(
            self.repo_root / "models/sherpa/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
            "parakeet-tdt-v3",
            ["*.int8.onnx", "tokens.txt"],
        )
        push_dir_files(
            self.repo_root / "models/sherpa/sherpa-onnx-streaming-zipformer-fr-2023-04-14",
            "zipformer-fr",
            ["*.int8.onnx", "tokens.txt"],
        )
        push_dir_files(
            self.repo_root / "models/sherpa/sherpa-onnx-streaming-zipformer-en-2023-06-26",
            "zipformer-en",
            ["*.int8.onnx", "tokens.txt"],
        )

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

        for emb_name in (
            "redimnet2-b3-vox2-lm.onnx",
            "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
        ):
            src_e = self.repo_root / "models/sherpa" / emb_name
            if src_e.exists():
                self.adb("push", str(src_e), f"{app_models}/{emb_name}", timeout=120)

        push_dir_files(
            self.repo_root / "models/sherpa/sherpa-onnx-reverb-diarization-v1",
            "reverb-diarization-v1",
            ["model*.onnx"],
        )
        push_dir_files(
            self.repo_root / "models/diarization/sortformer-v2.1",
            "sortformer-v2.1",
            ["diar_streaming_sortformer_4spk-v2.1.int8.onnx"],
        )

        self.adb("shell", "mkdir", "-p", f"{app_models}/separation")
        for sep_src in (
            self.repo_root / "models/separation/tiger-speech-small/tiger_small_16k_opt.onnx",
            self.repo_root / "models/separation/wesep-bsrnn-ecapa-onnx/wesep_tse_full_int8.onnx",
        ):
            if sep_src.exists():
                self.adb("push", str(sep_src), f"{app_models}/separation/{sep_src.name}", timeout=120)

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
        self.adb("shell", "uiautomator", "dump", "/sdcard/libretrans_mv_ui.xml", timeout=25)
        xml_text = self.adb("shell", "cat", "/sdcard/libretrans_mv_ui.xml", timeout=15).stdout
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

    def find_all_nodes(
        self,
        root: ET.Element,
        *,
        res_id_prefix: str | None = None,
        text_contains: str | None = None,
    ) -> list[ET.Element]:
        out = []
        for node in root.iter("node"):
            rid = node.get("resource-id", "")
            txt = node.get("text", "")
            if res_id_prefix:
                short = rid.split("/")[-1]
                if not short.startswith(res_id_prefix):
                    continue
            if text_contains and text_contains.lower() not in txt.lower():
                continue
            out.append(node)
        return out

    def bounds_rect(self, node: ET.Element) -> tuple[int, int, int, int]:
        nums = list(map(int, re.findall(r"\d+", node.get("bounds", ""))))
        assert len(nums) == 4, f"Bad bounds: {node.get('bounds')}"
        return nums[0], nums[1], nums[2], nums[3]

    def bounds_center(self, node: ET.Element) -> tuple[int, int]:
        x1, y1, x2, y2 = self.bounds_rect(node)
        return (x1 + x2) // 2, (y1 + y2) // 2

    def dismiss_anr_if_any(self, root: ET.Element) -> bool:
        wait_btn = self.find_node(root, text_contains="Wait")
        if wait_btn is not None and any("isn't responding" in t.lower() for t in self.all_texts(root)):
            wx, wy = self.bounds_center(wait_btn)
            self.adb("shell", "input", "tap", str(wx), str(wy))
            time.sleep(0.8)
            return True
        return False

    def tap_node(
        self,
        *,
        res_id: str | None = None,
        text_contains: str | None = None,
        desc_contains: str | None = None,
        timeout_s: float = 12.0,
        label: str = "",
    ) -> tuple[int, int, int, int]:
        deadline = time.monotonic() + timeout_s
        last_texts: list[str] = []
        while time.monotonic() < deadline:
            root, _ = self.dump_ui()
            if self.dismiss_anr_if_any(root):
                continue
            last_texts = self.all_texts(root)
            node = self.find_node(root, res_id=res_id, text_contains=text_contains, desc_contains=desc_contains)
            if node is not None:
                rect = self.bounds_rect(node)
                x, y = (rect[0] + rect[2]) // 2, (rect[1] + rect[3]) // 2
                print(f"  [tap] {label or res_id or text_contains or desc_contains} @ ({x}, {y})", flush=True)
                self.adb("shell", "input", "tap", str(x), str(y))
                time.sleep(0.8)
                return rect
            time.sleep(0.7)
        raise AssertionError(
            f"Could not find UI target (res_id={res_id}, text={text_contains}, desc={desc_contains}); "
            f"visible texts={last_texts[:35]}"
        )

    def wait_for_text(self, needles: list[str], timeout_s: float = 45.0, match_all: bool = False) -> list[str]:
        deadline = time.monotonic() + timeout_s
        last_texts: list[str] = []
        while time.monotonic() < deadline:
            root, _ = self.dump_ui()
            if self.dismiss_anr_if_any(root):
                continue
            last_texts = self.all_texts(root)
            joined = "\n".join(last_texts).lower()
            hits = [n for n in needles if n.lower() in joined]
            if (match_all and len(hits) == len(needles)) or (not match_all and len(hits) > 0):
                return last_texts
            time.sleep(1.0)
        raise AssertionError(f"Timed out waiting for {needles}; visible texts={last_texts[:40]}")

    def wait_for_assignment_count(self, expected_min: int, timeout_s: float = 65.0) -> list[dict]:
        deadline = time.monotonic() + timeout_s
        assigns: list[dict] = []
        while time.monotonic() < deadline:
            logs = self.adb("logcat", "-d", check=False).stdout
            assigns = parse_speaker_assignments(logs)
            if len(assigns) >= expected_min:
                return assigns
            time.sleep(1.0)
        return assigns

    def get_logcat(self) -> str:
        return self.adb("logcat", "-d", check=False).stdout

    def assert_no_crash(self, stage: str):
        pid = self.adb("shell", "pidof", PACKAGE, check=False).stdout.strip()
        assert pid, f"App process {PACKAGE} died during stage '{stage}'"
        logs = self.get_logcat()
        bad = [
            ln
            for ln in logs.splitlines()
            if any(k in ln for k in ("FATAL EXCEPTION", "UnsatisfiedLinkError", "Fatal signal"))
            and ("libretrans" in ln.lower() or "AndroidRuntime" in ln or "libc" in ln)
        ]
        assert not bad, f"Crash/JNI failure in logcat during '{stage}':\n" + "\n".join(bad[:15])

    def record(self, name: str, passed: bool, detail: str = ""):
        self.results.append({"step": name, "passed": passed, "detail": detail})
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}", flush=True)

    def ensure_listening_state(self, want_listening: bool):
        root, _ = self.dump_ui()
        if want_listening:
            if self.find_node(root, text_contains="Play") is not None:
                self.tap_node(text_contains="Play", label="Start Listening (Play)")
            self.wait_for_text(["Pause"], timeout_s=10, match_all=True)
        else:
            if self.find_node(root, text_contains="Pause") is not None:
                self.tap_node(text_contains="Pause", label="Pause Listening")
            self.wait_for_text(["Play"], timeout_s=10, match_all=True)

    def _inject_with_ranchu_retry(self, wav_path: Path, trailing_silence_s: float = 1.8, settle_s: float = 1.4):
        for attempt in range(3):
            self.ensure_listening_state(True)
            time.sleep(settle_s + attempt * 0.5)
            self.audio_bus.inject_mic_wav(wav_path, trailing_silence_s=trailing_silence_s)
            onset_deadline = time.monotonic() + 3.5
            saw_vad = False
            while time.monotonic() < onset_deadline:
                cur_logs = self.get_logcat()
                if "VAD speech onset" in cur_logs or parse_speaker_assignments(cur_logs):
                    saw_vad = True
                    break
                time.sleep(0.4)
            if saw_vad or attempt == 2:
                break
            print(f"  [ranchu-retry] Emulator HAL dropped gRPC mic frames (attempt {attempt + 1}); retrying...", flush=True)
            self.ensure_listening_state(False)
            time.sleep(1.0)

    def inject_and_capture_turn(
        self,
        wav_path: Path,
        out_wav: Path,
        expected_min_new_assigns: int = 1,
        expected_keywords: list[str] | None = None,
        trailing_silence_s: float = 1.8,
        post_text_playback_wait_s: float = 7.0,
    ) -> dict:
        # Follow proven Pause -> start_speaker_capture -> Play -> inject -> Pause -> stop_speaker_capture
        # lifecycle so Android Emulator's ranchu Audio HAL never hits pcm_readi I/O errors across turns.
        self.ensure_listening_state(False)
        time.sleep(0.4)
        self.adb("logcat", "-c", check=False)
        rec = self.audio_bus.start_speaker_capture(out_wav, sample_rate=48000, stereo=True)
        try:
            self._inject_with_ranchu_retry(wav_path, trailing_silence_s=trailing_silence_s, settle_s=1.4)
            assigns = self.wait_for_assignment_count(expected_min_new_assigns, timeout_s=55.0)
            if expected_keywords:
                try:
                    self.wait_for_text(expected_keywords, timeout_s=45.0, match_all=False)
                except AssertionError as exc:
                    print(f"  [wait_for_text warning] {exc}", flush=True)
            time.sleep(post_text_playback_wait_s)
            self.ensure_listening_state(False)
            time.sleep(0.4)
        finally:
            self.audio_bus.stop_speaker_capture(rec)
        turn_logs = self.get_logcat()
        assigns = parse_speaker_assignments(turn_logs)
        stats = wav_stats(out_wav)
        asr = transcribe_wav_via_speaches(out_wav, lang="en")
        print(
            f"  [turn-capture] {out_wav.name}: assigns={[a['label'] for a in assigns]} "
            f"peak={stats['peak']} rms={stats['rms']} "
            f"mean_ILD={stats['mean_active_ild_db']}dB (L={stats['max_left_ild_db']}, R={stats['min_right_ild_db']}) "
            f"ASR='{asr}'",
            flush=True,
        )
        return {
            "wav": str(out_wav),
            "stats": stats,
            "asr": asr,
            "assignments": assigns,
            "logs": turn_logs,
        }

    def run_suite(self, fixtures: dict[str, Path]):
        # Install & push models
        self.adb("uninstall", PACKAGE, check=False)
        print(f"==> Installing {self.apk}...", flush=True)
        self.adb("install", "-r", "-g", str(self.apk), timeout=120)
        for perm in (
            "android.permission.RECORD_AUDIO",
            "android.permission.BLUETOOTH_CONNECT",
            "android.permission.POST_NOTIFICATIONS",
        ):
            self.adb("shell", "pm", "grant", PACKAGE, perm, check=False)

        self.adb("reverse", "--remove-all", check=False)
        self.adb("logcat", "-c", check=False)
        self.adb("shell", "am", "start", "-W", "-n", f"{PACKAGE}/{ACTIVITY}")
        time.sleep(2.5)
        self.push_real_offline_models()
        self.adb("shell", "am", "force-stop", PACKAGE)
        self.adb("logcat", "-c", check=False)
        self.adb("shell", "am", "start", "-W", "-n", f"{PACKAGE}/{ACTIVITY}")
        time.sleep(2.5)

        self.assert_no_crash("cold_launch")
        self.wait_for_text(["On-Device", "Server", "Settings", "12", "3", "6", "9"], timeout_s=15, match_all=True)
        self.tap_node(text_contains="On-Device", label="Select On-Device mode")
        time.sleep(1.0)
        self.ensure_listening_state(False)
        self.screenshot("00_launch_on_device")

        # ===================================================================
        # SCENARIO 1: 3-Speaker Conversation + Spatial Seating + Return Match
        # ===================================================================
        print("\n=== SCENARIO 1: 3-Speaker Conversation + Spatial Seating (L / R / C) + Return Match ===", flush=True)
        boot_logs = self.get_logcat()

        t1 = self.inject_and_capture_turn(
            fixtures["spk1_turn1"],
            self.out_dir / "s1_turn1_spkA.wav",
            expected_min_new_assigns=1,
            expected_keywords=["romanticism", "determinism", "goethe", "fichte", "schlegel", "gott"],
            post_text_playback_wait_s=8.0,
        )
        self.screenshot("01_s1_turn1_spk1_left")

        t2 = self.inject_and_capture_turn(
            fixtures["spk2_turn2"],
            self.out_dir / "s1_turn2_spkB.wav",
            expected_min_new_assigns=1,
            expected_keywords=["aerosmith", "cancelled", "canceled", "concerts", "shows", "tour"],
            post_text_playback_wait_s=7.0,
        )
        self.screenshot("02_s1_turn2_spk2_right")

        t3 = self.inject_and_capture_turn(
            fixtures["spk3_turn3"],
            self.out_dir / "s1_turn3_spkC.wav",
            expected_min_new_assigns=1,
            expected_keywords=["parks", "african", "conservation", "entry", "entrance", "fees", "daily"],
            post_text_playback_wait_s=8.0,
        )
        self.screenshot("03_s1_turn3_spk3_center")

        t4 = self.inject_and_capture_turn(
            fixtures["spk1_turn4_return"],
            self.out_dir / "s1_turn4_spkA_return.wav",
            expected_min_new_assigns=1,
            expected_keywords=["insects", "wings", "fold", "dragon", "mayflies", "today", "flies"],
            post_text_playback_wait_s=8.0,
        )
        self.assert_no_crash("scenario_1_3spk")
        self.screenshot("04_s1_turn4_spk1_return")

        s1_logs = "\n".join([boot_logs, t1["logs"], t2["logs"], t3["logs"], t4["logs"]])
        (self.out_dir / "logcat_scenario1.txt").write_text(s1_logs)
        t1_assigns = t1["assignments"]
        t2_assigns = t2["assignments"]
        t3_assigns = t3["assignments"]
        t4_assigns = t4["assignments"]
        s1_assigns = t1_assigns + t2_assigns + t3_assigns + t4_assigns
        print(f"  [Scenario 1 Per-Turn Assignments] T1={t1_assigns}\n  T2={t2_assigns}\n  T3={t3_assigns}\n  T4={t4_assigns}", flush=True)

        root_s1, _ = self.dump_ui()
        s1_texts = self.all_texts(root_s1)
        s1_joined = "\n".join(s1_texts)
        has_redim = "Loaded ReDimNet2-B3 2026 SOTA speaker embedding model" in s1_logs
        has_profile = "Configured SpeakerRegistry v2 profile='redimnet2'" in s1_logs

        t1_labels = [a["label"] for a in t1_assigns if not a["passer_by"]]
        t2_labels = [a["label"] for a in t2_assigns if not a["passer_by"]]
        t3_labels = [a["label"] for a in t3_assigns if not a["passer_by"]]
        t4_labels = [a["label"] for a in t4_assigns if not a["passer_by"]]
        distinct_3 = (
            bool(t1_labels and t2_labels and t3_labels)
            and len({t1_labels[0], t2_labels[0], t3_labels[0]}) == 3
        )
        spk1_returned = (
            bool(t1_labels and t4_labels)
            and all(lbl == t1_labels[0] for lbl in t4_labels)
            and all(not a["is_new"] for a in t4_assigns if not a["passer_by"])
        )
        all_s1_labels = t1_labels + t2_labels + t3_labels + t4_labels
        no_spurious_spk4 = "Speaker 4" not in all_s1_labels and "Speaker 4" not in s1_joined
        ui_has_3_spks = all(lbl in s1_joined for lbl in ("Speaker 1", "Speaker 2", "Speaker 3"))

        ild_t1 = t1["stats"]["mean_active_ild_db"]
        ild_t2 = t2["stats"]["mean_active_ild_db"]
        ild_t3 = t3["stats"]["mean_active_ild_db"]
        ild_t4 = t4["stats"]["mean_active_ild_db"]
        opposite_ild = (ild_t1 > 0.8 and ild_t2 < -0.8) or (t1["stats"]["max_left_ild_db"] > 1.0 and t2["stats"]["min_right_ild_db"] < -1.0)
        center_balanced = abs(ild_t3) < 2.0 and t3["stats"]["peak"] > 0.03
        return_left_ild = ild_t4 > 0.8 or t4["stats"]["max_left_ild_db"] > 1.0
        all_audible = all(t["stats"]["peak"] > 0.03 for t in (t1, t2, t3, t4))

        def _strip_logs(d: dict) -> dict:
            return {k: v for k, v in d.items() if k != "logs"}

        self.metrics["scenario_1"] = {
            "redimnet2_loaded": has_redim,
            "redimnet2_profile": has_profile,
            "per_turn_labels": {"T1": t1_labels, "T2": t2_labels, "T3": t3_labels, "T4": t4_labels},
            "assignments": s1_assigns,
            "ui_has_3_speakers": ui_has_3_spks,
            "turn1_spk1_left": _strip_logs(t1),
            "turn2_spk2_right": _strip_logs(t2),
            "turn3_spk3_center": _strip_logs(t3),
            "turn4_spk1_return": _strip_logs(t4),
            "ild_db": {"turn1": ild_t1, "turn2": ild_t2, "turn3": ild_t3, "turn4": ild_t4},
        }
        t4_cos = [a["cos"] for a in t4_assigns if not a["passer_by"]]
        self.record(
            "01a_3spk_distinct_and_return_rematch",
            has_redim and has_profile and distinct_3 and spk1_returned and no_spurious_spk4 and ui_has_3_spks,
            f"T1={t1_labels} T2={t2_labels} T3={t3_labels} T4_return={t4_labels} return_cos={t4_cos} "
            f"no_spk4={no_spurious_spk4} ui_3spk={ui_has_3_spks}",
        )
        self.record(
            "01b_spatial_seating_left_right_center_ild",
            all_audible and opposite_ild and center_balanced and return_left_ild,
            f"mean_ILD_dB: Spk1(L)={ild_t1:+.2f}, Spk2(R)={ild_t2:+.2f}, Spk3(C)={ild_t3:+.2f}, Spk1_ret(L)={ild_t4:+.2f} "
            f"(peaks={[t['stats']['peak'] for t in (t1, t2, t3, t4)]})",
        )

        # ===================================================================
        # SCENARIO 2: Zero-Gap Continuous Speaker Switch (0 ms pause)
        # ===================================================================
        print("\n=== SCENARIO 2: Zero-Gap Continuous Speaker Switch (0 ms pause) ===", flush=True)
        self.ensure_listening_state(False)
        time.sleep(0.4)
        self.adb("logcat", "-c", check=False)
        zg_wav = self.out_dir / "s2_zero_gap_speaker_out.wav"
        rec_zg = self.audio_bus.start_speaker_capture(zg_wav, sample_rate=48000, stereo=True)
        try:
            self._inject_with_ranchu_retry(fixtures["zero_gap"], trailing_silence_s=1.8, settle_s=1.4)
            zg_assigns = self.wait_for_assignment_count(2, timeout_s=60.0)
            time.sleep(10.0)
            self.ensure_listening_state(False)
            time.sleep(0.4)
        finally:
            self.audio_bus.stop_speaker_capture(rec_zg)
        self.assert_no_crash("scenario_2_zero_gap")
        self.screenshot("05_s2_zero_gap_split")

        s2_logs = self.get_logcat()
        (self.out_dir / "logcat_scenario2.txt").write_text(s2_logs)
        s2_diar = parse_tag_messages(s2_logs, RE_DIAR_LOG)
        s2_assigns = parse_speaker_assignments(s2_logs)
        zg_stats = wav_stats(zg_wav)
        zg_asr = transcribe_wav_via_speaches(zg_wav, lang="en")
        print(f"  [Scenario 2 Diarize logs] {s2_diar}", flush=True)
        print(f"  [Scenario 2 Assignments] {json.dumps(s2_assigns, indent=2)}", flush=True)
        print(f"  [Scenario 2 Audio] stats={zg_stats} ASR='{zg_asr}'", flush=True)

        diar_split_logged = any(
            ("split" in m.lower() and ("turn" in m.lower() or "segment" in m.lower()))
            for m in s2_diar
        )
        distinct_zg_spks = len({a["label"] for a in s2_assigns if not a["passer_by"]})
        self.metrics["scenario_2"] = {
            "diarize_logs": s2_diar,
            "assignments": s2_assigns,
            "distinct_speakers": distinct_zg_spks,
            "speaker_wav": str(zg_wav),
            "stats": zg_stats,
            "asr": zg_asr,
        }
        self.record(
            "02_zero_gap_continuous_speaker_switch",
            diar_split_logged and len(s2_assigns) >= 2 and distinct_zg_spks >= 2 and zg_stats["peak"] > 0.03,
            f"diar_split_logged={diar_split_logged} assigns={[a['label'] for a in s2_assigns]} "
            f"distinct={distinct_zg_spks} peak={zg_stats['peak']} ASR='{zg_asr[:90]}'",
        )

        # ===================================================================
        # SCENARIO 3: Simultaneous 2-Speaker Overlap Mixture (0 dB SIR, 0.35s stagger)
        # ===================================================================
        print("\n=== SCENARIO 3: Simultaneous 2-Speaker Overlap Mixture ===", flush=True)
        self.ensure_listening_state(False)
        time.sleep(1.0)
        self.adb("logcat", "-c", check=False)
        ov_wav = self.out_dir / "s3_overlap_speaker_out.wav"
        rec_ov = self.audio_bus.start_speaker_capture(ov_wav, sample_rate=48000, stereo=True)
        try:
            self._inject_with_ranchu_retry(fixtures["overlap_2spk"], trailing_silence_s=2.0, settle_s=2.0)
            self.wait_for_assignment_count(1, timeout_s=65.0)
            time.sleep(10.0)
            self.ensure_listening_state(False)
            time.sleep(0.5)
        finally:
            self.audio_bus.stop_speaker_capture(rec_ov)
        self.assert_no_crash("scenario_3_overlap")
        self.screenshot("06_s3_overlap_2spk")

        s3_logs = self.get_logcat()
        (self.out_dir / "logcat_scenario3.txt").write_text(s3_logs)
        s3_sep = parse_tag_messages(s3_logs, RE_SEP_LOG)
        s3_diar = parse_tag_messages(s3_logs, RE_DIAR_LOG)
        s3_assigns = parse_speaker_assignments(s3_logs)
        ov_stats = wav_stats(ov_wav)
        ov_asr = transcribe_wav_via_speaches(ov_wav, lang="en")
        print(f"  [Scenario 3 Separation logs] {s3_sep}", flush=True)
        print(f"  [Scenario 3 Diarize logs] {s3_diar}", flush=True)
        print(f"  [Scenario 3 Assignments] {json.dumps(s3_assigns, indent=2)}", flush=True)
        print(f"  [Scenario 3 Audio] stats={ov_stats} ASR='{ov_asr}'", flush=True)

        sep_triggered = len(s3_sep) > 0
        sep_latency_ms = None
        for m in s3_sep:
            lm = re.search(r"in\s+(\d+)ms", m)
            if lm:
                sep_latency_ms = int(lm.group(1))
        self.metrics["scenario_3"] = {
            "separation_triggered": sep_triggered,
            "separation_logs": s3_sep,
            "separation_latency_ms": sep_latency_ms,
            "diarize_logs": s3_diar,
            "assignments": s3_assigns,
            "speaker_wav": str(ov_wav),
            "stats": ov_stats,
            "asr": ov_asr,
        }
        self.record(
            "03_simultaneous_2spk_overlap_separation",
            sep_triggered and ov_stats["peak"] > 0.03,
            f"LibreTransSep_triggered={sep_triggered} sep_logs={s3_sep} latency_ms={sep_latency_ms} "
            f"diar_logs={s3_diar} assigns={[a['label'] for a in s3_assigns]} peak={ov_stats['peak']}",
        )

        # ===================================================================
        # SCENARIO 4: Speaker Matching UX Full Flow
        #   Hear -> Reassign Line -> Split into new speaker -> Merge + Undo -> Forget
        # ===================================================================
        print("\n=== SCENARIO 4: Speaker Matching UX Full Flow ===", flush=True)
        self.adb("logcat", "-c", check=False)
        self.ensure_listening_state(False)
        time.sleep(0.8)
        root_pre4, _ = self.dump_ui()
        if self.find_node(root_pre4, text_contains="Later") is not None:
            self.tap_node(text_contains="Later", label="Dismiss Same-voice prompt before Scenario 4")
            time.sleep(0.6)

        # Helper to tap a visible conversation-log speaker chip (so activeTurnId != null!)
        def open_log_speaker_dialog(preferred_ids: list[str] | None = None) -> tuple[str, str]:
            root, _ = self.dump_ui()
            chips = self.find_all_nodes(root, res_id_prefix="log_speaker_")
            # Require chips to be fully inside the visible LazyColumn viewport (below top bar & Clear pill, above radar)
            visible = []
            for ch in chips:
                rid = ch.get("resource-id", "").split("/")[-1]
                rect = self.bounds_rect(ch)
                txt = "".join((n.get("text") or "") for n in ch.iter("node")).strip()
                if txt and rect[1] >= 360 and rect[3] <= 1520 and (rect[3] - rect[1]) >= 25:
                    visible.append((rid, txt, rect))
            assert visible, f"No fully visible log_speaker_* chips found; texts={self.all_texts(root)[:35]}"
            chosen = None
            if preferred_ids:
                for pid in preferred_ids:
                    for item in visible:
                        if item[0] == pid:
                            chosen = item
                            break
                    if chosen:
                        break
            if chosen is None:
                chosen = visible[0]
            rid, txt, rect = chosen
            cx, cy = (rect[0] + rect[2]) // 2, (rect[1] + rect[3]) // 2
            print(f"  [tap log chip] {rid} ('{txt}') @ ({cx}, {cy}) rect={rect}", flush=True)
            self.adb("shell", "input", "tap", str(cx), str(cy))
            time.sleep(0.9)
            return rid, txt

        # 4a. Open SpeakerRenameDialog from a conversation-log chip & verify all 4 controls
        chip_rid, chip_txt = open_log_speaker_dialog(["log_speaker_1", "log_speaker_2", "log_speaker_0"])
        self.screenshot("07_s4_speaker_rename_dialog")
        root_dlg, _ = self.dump_ui()
        dlg_texts = self.all_texts(root_dlg)
        has_hear = self.find_node(root_dlg, res_id="dialog_hear_voice_btn") is not None or self.find_node(root_dlg, text_contains="Hear") is not None
        has_merge = self.find_node(root_dlg, res_id="merge_manual_expand_btn") is not None or self.find_node(root_dlg, text_contains="Merge with another voice") is not None
        has_reassign = self.find_node(root_dlg, res_id="reassign_turn_expand_btn") is not None or self.find_node(root_dlg, text_contains="Reassign only this line") is not None
        has_forget = self.find_node(root_dlg, res_id="forget_speaker_btn") is not None or self.find_node(root_dlg, text_contains="Forget this voice") is not None
        self.record(
            "04a_dialog_shows_all_speaker_controls",
            has_hear and has_merge and has_reassign and has_forget,
            f"chip={chip_rid}('{chip_txt}') Hear={has_hear} Merge={has_merge} Reassign={has_reassign} Forget={has_forget}",
        )

        # 4b. Tap Hear -> verify audible voice preview playback (peak > 0.02)
        # Note: Compose Dialog creates a separate Window without testTagsAsResourceId, so match dialog buttons by text.
        hear_wav = self.out_dir / "s4_hear_voice_preview.wav"
        rec_hear = self.audio_bus.start_speaker_capture(hear_wav, sample_rate=48000, stereo=True)
        try:
            self.tap_node(text_contains="Hear", label="Tap Hear voice preview")
            time.sleep(2.8)
        finally:
            self.audio_bus.stop_speaker_capture(rec_hear)
        hear_stats = wav_stats(hear_wav)
        print(f"  [Scenario 4b Hear Preview] {hear_stats}", flush=True)
        self.record(
            "04b_hear_voice_preview_audio",
            hear_stats["peak"] > 0.02,
            f"peak={hear_stats['peak']} rms={hear_stats['rms']} mean_ILD={hear_stats['mean_active_ild_db']}dB",
        )

        # 4c. Test 'Reassign only this line' -> 'Move line to ...'
        self.tap_node(text_contains="Reassign only this line", label="Expand Reassign only this line")
        time.sleep(0.5)
        self.screenshot("08_s4_reassign_and_split_picker")
        root_rp, _ = self.dump_ui()
        move_node = self.find_node(root_rp, text_contains="Move line to ")
        if move_node is None:
            self.adb("shell", "input", "swipe", "540", "1450", "540", "900", "300")
            time.sleep(0.5)
            root_rp, _ = self.dump_ui()
            move_node = self.find_node(root_rp, text_contains="Move line to ")
        reassign_ok = False
        reassigned_to_rid = None
        reassigned_to_label = ""
        if move_node is not None:
            move_txt = move_node.get("text", "")
            reassigned_to_label = move_txt.replace("Move line to ", "").strip()
            m_num = re.search(r"Speaker\s+(\d+)", reassigned_to_label)
            if m_num:
                reassigned_to_rid = f"log_speaker_{int(m_num.group(1)) - 1}"
            self.tap_node(text_contains=move_txt, label=f"Tap '{move_txt}'")
            time.sleep(0.9)
            self.screenshot("09_s4_after_reassign_line")
            self.assert_no_crash("scenario_4c_reassign_line")
            reassign_ok = True
        self.record(
            "04c_reassign_single_line",
            reassign_ok,
            f"moved single line from {chip_rid}('{chip_txt}') -> {reassigned_to_rid}('{reassigned_to_label}')",
        )

        # 4d. Re-open a log chip -> 'Reassign only this line' -> 'Split into a new speaker'
        root_pre_split, _ = self.dump_ui()
        pre_split_ids = {
            int(c.split("_")[-1])
            for c in (n.get("resource-id", "").split("/")[-1] for n in self.find_all_nodes(root_pre_split, res_id_prefix="log_speaker_"))
            if c.split("_")[-1].isdigit()
        }
        open_log_speaker_dialog([reassigned_to_rid] if reassigned_to_rid else None)
        self.tap_node(text_contains="Reassign only this line", label="Expand Reassign for Split")
        time.sleep(0.5)
        root_sp, _ = self.dump_ui()
        if self.find_node(root_sp, text_contains="Split into a new speaker") is None:
            self.adb("shell", "input", "swipe", "540", "1450", "540", "900", "300")
            time.sleep(0.5)
        self.tap_node(text_contains="Split into a new speaker", label="Tap Split into a new speaker")
        time.sleep(1.0)
        self.screenshot("10_s4_after_split_new_speaker")
        root_after_split, _ = self.dump_ui()
        split_chips = [n.get("resource-id", "").split("/")[-1] for n in self.find_all_nodes(root_after_split, res_id_prefix="log_speaker_")]
        split_ids = sorted({int(c.split("_")[-1]) for c in split_chips if c.split("_")[-1].isdigit()})
        created_ids = sorted(set(split_ids) - pre_split_ids)
        new_spk_id = created_ids[-1] if created_ids else (max(split_ids) if split_ids else None)
        new_spk_label = f"Speaker {new_spk_id + 1}" if new_spk_id is not None else ""
        split_created = bool(created_ids)
        self.assert_no_crash("scenario_4d_split_line")
        self.record(
            "04d_split_line_into_new_speaker",
            split_created,
            f"pre_split_ids={sorted(pre_split_ids)} post_split_ids={split_ids} created_ids={created_ids} new_speaker='{new_spk_label}'",
        )

        # 4e. Manual Merge + Undo snackbar positioning check + Undo restoration
        merge_source_rid = f"log_speaker_{new_spk_id}" if new_spk_id is not None else "log_speaker_1"
        merge_source_label = new_spk_label or "Speaker 2"
        open_log_speaker_dialog([merge_source_rid])
        self.tap_node(text_contains="Merge with another voice", label="Expand Merge with another voice")
        time.sleep(0.5)
        self.screenshot("11_s4_merge_picker")
        root_mp, _ = self.dump_ui()
        compare_btn = self.find_node(root_mp, text_contains="1s+1s")
        merge_compare_ok = False
        merge_compare_peak = 0.0
        if compare_btn is not None:
            self.adb("logcat", "-c", check=False)
            cmp_wav = self.out_dir / "s4_merge_compare_1s1s.wav"
            rec_cmp = self.audio_bus.start_speaker_capture(cmp_wav, sample_rate=48000, stereo=True)
            try:
                cx, cy = self.bounds_center(compare_btn)
                print(f"  [tap] Compare 1s+1s merge voices @ ({cx}, {cy})", flush=True)
                self.adb("shell", "input", "tap", str(cx), str(cy))
                time.sleep(0.7)
                self.screenshot("11b_s4_merge_compare_1s1s")
                time.sleep(2.3)
            finally:
                self.audio_bus.stop_speaker_capture(rec_cmp)
            cmp_stats = wav_stats(cmp_wav)
            cmp_logs = self.get_logcat()
            merge_compare_peak = cmp_stats["peak"]
            merge_compare_ok = cmp_stats["peak"] > 0.05 and "Merge 1s+1s compare:" in cmp_logs
            print(f"  [Scenario 4e 1s+1s Compare] stats={cmp_stats} logged={'Merge 1s+1s compare:' in cmp_logs}", flush=True)
            root_mp, _ = self.dump_ui()
        # Each merge candidate row inside the expanded picker has an exact "Merge" text button
        merge_row_btn = None
        for n in root_mp.iter("node"):
            if (n.get("text") or "").strip() == "Merge":
                merge_row_btn = n
                break
        if merge_row_btn is None:
            self.adb("shell", "input", "swipe", "540", "1450", "540", "900", "300")
            time.sleep(0.4)
            root_mp, _ = self.dump_ui()
            for n in root_mp.iter("node"):
                if (n.get("text") or "").strip() == "Merge":
                    merge_row_btn = n
                    break
        assert merge_row_btn is not None, f"No 'Merge' row button in Merge picker! texts={self.all_texts(root_mp)[:35]}"
        mx, my = self.bounds_center(merge_row_btn)
        print(f"  [tap] Merge {merge_source_label} into top candidate @ ({mx}, {my})", flush=True)
        self.adb("shell", "input", "tap", str(mx), str(my))
        time.sleep(0.7)

        snack_texts = self.wait_for_text(["Merged", "Undo"], timeout_s=8.0, match_all=True)
        self.screenshot("12_s4_merge_undo_snackbar")
        root_snk, _ = self.dump_ui()
        undo_node = self.find_node(root_snk, text_contains="Undo")
        undo_rect = self.bounds_rect(undo_node) if undo_node is not None else (0, 0, 0, 0)
        wm_out = self.adb("shell", "wm", "size", check=False).stdout
        m_wh = re.search(r"(\d+)x(\d+)", wm_out)
        screen_h = int(m_wh.group(2)) if m_wh else 2400
        snackbar_above_nav = undo_node is not None and undo_rect[3] <= (screen_h - 100)

        self.tap_node(text_contains="Undo", label="Tap Undo merge snackbar")
        self.wait_for_text(["Undid merge"], timeout_s=8.0, match_all=True)
        time.sleep(0.6)
        self.screenshot("13_s4_after_undo_restored")
        root_undone, _ = self.dump_ui()
        restored_ok = (
            self.find_node(root_undone, res_id=merge_source_rid) is not None
            or self.find_node(root_undone, text_contains=merge_source_label) is not None
        )
        self.assert_no_crash("scenario_4e_merge_and_undo")
        self.record(
            "04e_manual_merge_snackbar_and_undo",
            merge_compare_ok and snackbar_above_nav and restored_ok,
            f"compare_1s1s={merge_compare_ok} (peak={merge_compare_peak}), merged {merge_source_label}, undo_rect={undo_rect} (screen_h={screen_h}, above_nav={snackbar_above_nav}), restored={restored_ok}",
        )

        # 4f. Forget this voice -> verify 'Forgot ...' removes speaker cleanly
        open_log_speaker_dialog([merge_source_rid])
        root_fg, _ = self.dump_ui()
        if self.find_node(root_fg, text_contains="Forget this voice") is None:
            self.adb("shell", "input", "swipe", "540", "1450", "540", "900", "300")
            time.sleep(0.4)
        self.tap_node(text_contains="Forget this voice", label=f"Tap Forget this voice for {merge_source_label}")
        forgot_ok = False
        try:
            self.wait_for_text(["Forgot"], timeout_s=8.0, match_all=False)
            forgot_ok = True
        except AssertionError:
            forgot_ok = False
        time.sleep(0.6)
        self.screenshot("14_s4_after_forget_speaker")
        self.assert_no_crash("scenario_4f_forget_speaker")
        self.record(
            "04f_forget_speaker_voice",
            forgot_ok,
            f"Forgot notice verified={forgot_ok} for {merge_source_label}",
        )

        self.metrics["scenario_4"] = {
            "hear_preview": hear_stats,
            "split_new_speaker": new_spk_label,
            "undo_snackbar_rect": list(undo_rect),
            "screen_height": screen_h,
            "snackbar_above_nav": snackbar_above_nav,
            "undo_restored": restored_ok,
            "forget_verified": forgot_ok,
        }

        (self.out_dir / "logcat_scenario4.txt").write_text(self.get_logcat())
        all_passed = all(r["passed"] for r in self.results)
        report = {
            "package": PACKAGE,
            "serial": self.serial,
            "grpc_port": self.grpc_port,
            "passed": all_passed,
            "passed_count": sum(1 for r in self.results if r["passed"]),
            "total_count": len(self.results),
            "steps": self.results,
            "metrics": self.metrics,
        }
        (self.out_dir / "report.json").write_text(json.dumps(report, indent=2))
        print(
            f"\n=== MULTI-VOICE E2E COMPLETE: {report['passed_count']}/{report['total_count']} CHECKS PASSED ===",
            flush=True,
        )
        if not all_passed:
            sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Multi-voice KVM emulator E2E test suite for libretrans Android")
    parser.add_argument(
        "--apk",
        default=Path("android/app/build/outputs/apk/debug/app-debug.apk"),
        type=Path,
    )
    parser.add_argument(
        "--out",
        default=Path("results/android-e2e-multivoice"),
        type=Path,
    )
    parser.add_argument("--avd", default="libretrans-aosp-x86_64-36")
    parser.add_argument("--port", type=int, default=5582)
    parser.add_argument("--grpc-port", type=int, default=8556)
    parser.add_argument("--serial", default=None)
    parser.add_argument("--fixtures-only", action="store_true", help="Only build bench/e2e_multivoice/ fixtures and exit")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    fixtures = build_multivoice_fixtures(repo_root)
    if args.fixtures_only:
        return

    runner = MultiVoiceE2ERunner(
        repo_root=repo_root,
        apk=args.apk.resolve(),
        out_dir=args.out.resolve(),
        port=args.port,
        grpc_port=args.grpc_port,
        reuse_serial=args.serial,
    )
    try:
        if not args.serial:
            runner.start_emulator(args.avd)
        else:
            runner.audio_bus.connect(timeout_s=30.0)
        runner.run_suite(fixtures)
    except SystemExit:
        raise
    except Exception as exc:
        print(f"MULTI-VOICE E2E CRASHED: {exc}", file=sys.stderr, flush=True)
        try:
            runner.screenshot("failure_state")
            (runner.out_dir / "logcat_failure.txt").write_text(runner.get_logcat())
        except Exception:
            pass
        sys.exit(1)


if __name__ == "__main__":
    main()
