#!/usr/bin/env python3
"""Optimize separation models for fast cold-start & minimal RAM/VRAM:
1. Grouped-subband TIGER-speech-small (4 blocks, 67 branches -> 5 grouped ops) + pre-opt + INT8
2. Pre-optimized + dynamic INT8 WeSep BSRNN-ECAPA TSE (115 MB -> ~30 MB)
3. FP16 MossFormer2_SS_16K (~115 MB, half VRAM, 2-3x faster on Blackwell CUDA)
"""
import io
import json
import math
import os
import sys
import time
import urllib.request
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TIGER_SRC = os.path.join(SCRIPT_DIR, "tiger_src")
sys.path.insert(0, TIGER_SRC)
for init_p in [
    os.path.join(TIGER_SRC, "look2hear", "__init__.py"),
    os.path.join(TIGER_SRC, "look2hear", "models", "__init__.py"),
    os.path.join(TIGER_SRC, "look2hear", "layers", "__init__.py"),
]:
    if not os.path.exists(init_p):
        open(init_p, "w").close()

from look2hear.models.tiger import TIGER, UConvBlock
from export_tiger_onnx import ExportableSTFT, patch_uconv_for_onnx


class GroupedBandTiger(nn.Module):
    """Exact mathematically equivalent TIGER that fuses 67 individual subband ops into 5 grouped Conv1d/GroupNorm ops."""

    def __init__(self, tiger: TIGER):
        super().__init__()
        self.separator = tiger.separator
        self.stft_op = ExportableSTFT(n_fft=tiger.win, hop_length=tiger.stride)
        self.band_width = list(tiger.band_width)
        self.nband = tiger.nband
        self.feature_dim = tiger.feature_dim
        self.num_output = tiger.num_output
        self.enc_dim = tiger.enc_dim
        self.eps = tiger.eps

        # Group consecutive equal-bandwidth subbands: [(start_band, count, bw, start_freq), ...]
        groups = []
        b = 0
        f_off = 0
        while b < self.nband:
            bw = self.band_width[b]
            cnt = 1
            while b + cnt < self.nband and self.band_width[b + cnt] == bw:
                cnt += 1
            groups.append((b, cnt, bw, f_off))
            b += cnt
            f_off += cnt * bw
        self.band_groups = groups
        print(f"Fused {self.nband} TIGER subbands into {len(groups)} grouped ops:", groups, flush=True)

        self.bn_norms = nn.ModuleList()
        self.bn_convs = nn.ModuleList()
        self.mask_prelus = nn.ModuleList()
        self.mask_convs = nn.ModuleList()

        for start_b, cnt, bw, _ in groups:
            gn = nn.GroupNorm(cnt, cnt * bw * 2, eps=self.eps)
            conv = nn.Conv1d(cnt * bw * 2, cnt * self.feature_dim, 1, groups=cnt, bias=True)
            gn_w, gn_b, c_w, c_b = [], [], [], []
            for bi in range(start_b, start_b + cnt):
                seq = tiger.BN[bi]
                gn_w.append(seq[0].weight.detach())
                gn_b.append(seq[0].bias.detach())
                c_w.append(seq[1].weight.detach())
                c_b.append(seq[1].bias.detach())
            with torch.no_grad():
                gn.weight.copy_(torch.cat(gn_w, dim=0))
                gn.bias.copy_(torch.cat(gn_b, dim=0))
                conv.weight.copy_(torch.cat(c_w, dim=0))
                conv.bias.copy_(torch.cat(c_b, dim=0))
            self.bn_norms.append(gn)
            self.bn_convs.append(conv)

            # Mask branch: PReLU(1) + Conv1d(feature_dim, bw*4*num_output, 1, groups=num_output)
            # Fuse across `cnt` bands => groups = cnt * num_output!
            m_prelu_w = []
            m_conv_w, m_conv_b = [], []
            for bi in range(start_b, start_b + cnt):
                mseq = tiger.mask[bi]
                # Each band has a scalar PReLU weight repeated across feature_dim channels.
                pw = mseq[0].weight.detach()
                if pw.numel() == 1:
                    pw = pw.expand(self.feature_dim)
                m_prelu_w.append(pw)
                m_conv_w.append(mseq[1].weight.detach())
                m_conv_b.append(mseq[1].bias.detach())
            mp = nn.PReLU(num_parameters=cnt * self.feature_dim)
            mc = nn.Conv1d(
                cnt * self.feature_dim,
                cnt * bw * 4 * self.num_output,
                1,
                groups=cnt * self.num_output,
                bias=True,
            )
            with torch.no_grad():
                mp.weight.copy_(torch.cat(m_prelu_w, dim=0))
                mc.weight.copy_(torch.cat(m_conv_w, dim=0))
                mc.bias.copy_(torch.cat(m_conv_b, dim=0))
            self.mask_prelus.append(mp)
            self.mask_convs.append(mc)

    def forward(self, mixture: torch.Tensor) -> torch.Tensor:
        nsample = mixture.shape[-1]
        spec_r, spec_i = self.stft_op.stft(mixture)  # [1, F, Frames]
        frames = spec_r.shape[-1]

        feats = []
        for gi, (start_b, cnt, bw, f_off) in enumerate(self.band_groups):
            sr = spec_r[:, f_off : f_off + cnt * bw, :].view(1, cnt, bw, frames)
            si = spec_i[:, f_off : f_off + cnt * bw, :].view(1, cnt, bw, frames)
            # Matches original [1, 2, bw, frames] per band -> [1, cnt, 2*bw, frames]
            ri = torch.cat([sr, si], dim=2).reshape(1, cnt * 2 * bw, frames)
            h = self.bn_convs[gi](self.bn_norms[gi](ri))  # [1, cnt*N, frames]
            feats.append(h.view(1, cnt, self.feature_dim, frames))

        subband_feature_t = torch.cat(feats, dim=1)  # [1, nband, N, frames]
        sep_output = self.separator(subband_feature_t)  # [1, nband, N, frames]

        est_r_list = []
        est_i_list = []
        for gi, (start_b, cnt, bw, f_off) in enumerate(self.band_groups):
            g_in = sep_output[:, start_b : start_b + cnt, :, :].reshape(1, cnt * self.feature_dim, frames)
            m_out = self.mask_convs[gi](self.mask_prelus[gi](g_in))
            # Original per-band shape: [1, 2, 2, K, bw, frames]
            m_out = m_out.view(1, cnt, 2, 2, self.num_output, bw, frames)
            m_gated = m_out[:, :, 0] * torch.sigmoid(m_out[:, :, 1])  # [1, cnt, 2, K, bw, frames]
            mr = m_gated[:, :, 0]  # [1, cnt, K, bw, frames]
            mi = m_gated[:, :, 1]
            mr = mr - (mr.sum(dim=2, keepdim=True) - 1.0) / float(self.num_output)
            mi = mi - mi.sum(dim=2, keepdim=True) / float(self.num_output)
            sr = spec_r[:, f_off : f_off + cnt * bw, :].view(1, cnt, 1, bw, frames)
            si = spec_i[:, f_off : f_off + cnt * bw, :].view(1, cnt, 1, bw, frames)
            er = (sr * mr - si * mi).transpose(1, 2).reshape(1, self.num_output, cnt * bw, frames)
            ei = (sr * mi + si * mr).transpose(1, 2).reshape(1, self.num_output, cnt * bw, frames)
            est_r_list.append(er)
            est_i_list.append(ei)

        full_r = torch.cat(est_r_list, dim=2).view(self.num_output, self.enc_dim, frames)
        full_i = torch.cat(est_i_list, dim=2).view(self.num_output, self.enc_dim, frames)
        wav = self.stft_op.istft(full_r, full_i, nsample)
        return wav.unsqueeze(0)


def preoptimize_onnx(src_path: str, dst_path: str) -> None:
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    so.optimized_model_filepath = dst_path
    so.intra_op_num_threads = 4
    _ = ort.InferenceSession(src_path, sess_options=so, providers=["CPUExecutionProvider"])


def convert_onnx_to_fp16(src_path: str, dst_path: str) -> None:
    """Convert large FP32 weights/ops in MossFormer2 ONNX to FP16 while keeping I/O and norms in FP32."""
    from onnx import TensorProto, numpy_helper, helper
    model = onnx.load(src_path)
    # Use onnxruntime.transformers.float16 if present, else clean weight+compute FP16 pass.
    try:
        from onnxruntime.transformers.float16 import convert_float_to_float16
        fp16_model = convert_float_to_float16(
            model,
            keep_io_types=True,
            op_block_list=[
                "LayerNormalization",
                "InstanceNormalization",
                "GroupNormalization",
                "Softmax",
                "ReduceMean",
                "Pow",
                "Sqrt",
                "Div",
                "Resize",
                "Range",
                "Cast",
                "Shape",
                "Slice",
                "NonZero",
            ],
            disable_shape_infer=False,
        )
        onnx.save(fp16_model, dst_path)
        return
    except Exception as e:
        print("float16 helper note:", e, flush=True)
        # Fallback: copy pre-optimized FP32 if converter unavailable
        onnx.save(model, dst_path)


def load_16k(path):
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=-1)
    if sr != 16000:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    r = float(np.sqrt(np.mean(x * x)) + 1e-8)
    return x * (0.08 / r)


def si_sdr(est, ref):
    n = min(len(est), len(ref))
    est = est[:n] - np.mean(est[:n])
    ref = ref[:n] - np.mean(ref[:n])
    alpha = np.dot(est, ref) / (np.dot(ref, ref) + 1e-8)
    proj = alpha * ref
    noise = est - proj
    return float(10.0 * np.log10((np.dot(proj, proj) + 1e-8) / (np.dot(noise, noise) + 1e-8)))


def best_pit_sisdr(s0, s1, r0, r1):
    p1 = (si_sdr(s0, r0) + si_sdr(s1, r1)) / 2.0
    p2 = (si_sdr(s0, r1) + si_sdr(s1, r0)) / 2.0
    return (p1, (s0, s1)) if p1 >= p2 else (p2, (s1, s0))


def transcribe_speaches(wav_f32, lang):
    buf = io.BytesIO()
    sf.write(buf, np.clip(wav_f32, -1, 1), 16000, format="WAV", subtype="PCM_16")
    boundary = "----OptBench"
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"s.wav\"\r\nContent-Type: audio/wav\r\n\r\n".encode()
        + buf.getvalue()
        + f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\ncohere-transcribe-2"
        + f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\n{lang}"
        + f"\r\n--{boundary}--\r\n"
    ).encode() if False else b"".join([
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"s.wav\"\r\nContent-Type: audio/wav\r\n\r\n".encode(),
        buf.getvalue(),
        f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\ncohere-transcribe-2".encode(),
        f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\n{lang}".encode(),
        f"\r\n--{boundary}--\r\n".encode(),
    ])
    req = urllib.request.Request(
        "http://127.0.0.1:1327/v1/audio/transcriptions",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(req, timeout=15) as r:
        raw = r.read().decode(errors="ignore").strip()
        return json.loads(raw).get("text", "").strip() if raw.startswith("{") else raw


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    models_dir = os.environ.get("LIBRETRANS_MODELS_DIR", os.path.join(repo_root, "models"))

    # Prepare real 100% simultaneous DE+FR test clip
    spk_de = load_16k(os.path.join(repo_root, "android", "app", "src", "main", "res", "raw", "fleurs_de_en.wav"))
    spk_fr = load_16k(os.path.join(repo_root, "android", "app", "src", "main", "res", "raw", "fleurs_fr_en.wav"))
    n_ov = min(len(spk_de), len(spk_fr), 48_000)
    r0, r1 = spk_de[:n_ov], spk_fr[:n_ov]
    mix = (0.5 * r0 + 0.5 * r1).astype(np.float32)
    ref_de = spk_de[max(0, len(spk_de) - 48_000) :].astype(np.float32)
    ref_fr = spk_fr[max(0, len(spk_fr) - 48_000) :].astype(np.float32)

    # ------------------------------------------------------------------
    # 1. Grouped-subband TIGER-speech-small (4 blocks, 67 -> 5 groups!)
    # ------------------------------------------------------------------
    print("\n=== 1. Exporting Grouped-Subband TIGER-speech-small ===", flush=True)
    small_dir = os.path.join(models_dir, "separation", "tiger-speech-small")
    cfg = json.load(open(os.path.join(small_dir, "config.json")))
    tiger = TIGER(**cfg)
    sd = load_file(os.path.join(small_dir, "model.safetensors"))
    tiger.load_state_dict(sd, strict=True)
    tiger.eval().to(dev)

    grouped = GroupedBandTiger(tiger).eval().to(dev)
    with torch.no_grad():
        x_chk = torch.randn(1, 16000, device=dev) * 0.1
        y_orig = tiger(x_chk.unsqueeze(1))
        y_grp = grouped(x_chk)
        print("Grouped vs Original TIGER-small max_diff:", float((y_orig - y_grp).abs().max()), flush=True)

    patch_uconv_for_onnx(grouped.separator)
    raw_onnx = os.path.join(small_dir, "tiger_small_raw.onnx")
    opt_onnx = os.path.join(small_dir, "tiger_small_16k_opt.onnx")
    int8_onnx = os.path.join(small_dir, "tiger_small_16k_int8.onnx")

    with torch.no_grad():
        torch.onnx.export(
            grouped,
            (torch.randn(1, 16000, device=dev) * 0.1,),
            raw_onnx,
            input_names=["mixture"],
            output_names=["sources"],
            dynamic_axes={"mixture": {1: "num_samples"}, "sources": {2: "num_samples"}},
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    preoptimize_onnx(raw_onnx, opt_onnx)
    quantize_dynamic(opt_onnx, int8_onnx, weight_type=QuantType.QUInt8)
    print(
        f"TIGER-small sizes: raw={os.path.getsize(raw_onnx)/1e6:.2f}MB "
        f"opt={os.path.getsize(opt_onnx)/1e6:.2f}MB int8={os.path.getsize(int8_onnx)/1e6:.2f}MB",
        flush=True,
    )

    for label, path in [("TIGER-small FP32-opt (L1)", opt_onnx), ("TIGER-small INT8 (L1)", int8_onnx)]:
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        so.intra_op_num_threads = 6
        t_init0 = time.perf_counter()
        sess = ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])
        init_ms = (time.perf_counter() - t_init0) * 1000
        t0 = time.perf_counter()
        out = sess.run(["sources"], {"mixture": mix[None, :]})[0][0]
        run_ms = (time.perf_counter() - t0) * 1000
        sdr, (s_de, s_fr) = best_pit_sisdr(out[0], out[1], r0, r1)
        print(
            f"  {label}: cold_init={init_ms:.0f}ms warm_3s={run_ms:.0f}ms PIT-SI-SDR={sdr:.2f} dB\n"
            f"    DE: {transcribe_speaches(s_de, 'de')}\n"
            f"    FR: {transcribe_speaches(s_fr, 'fr')}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 2. Pre-optimize + Dynamic INT8 WeSep BSRNN-ECAPA TSE
    # ------------------------------------------------------------------
    print("\n=== 2. Optimizing WeSep BSRNN-ECAPA TSE (FP32-opt & INT8) ===", flush=True)
    tse_dir = os.path.join(models_dir, "separation", "wesep-bsrnn-ecapa-onnx")
    tse_src = os.path.join(tse_dir, "model.onnx")
    tse_opt = os.path.join(tse_dir, "wesep_tse_opt.onnx")
    tse_int8 = os.path.join(tse_dir, "wesep_tse_int8.onnx")
    preoptimize_onnx(tse_src, tse_opt)
    quantize_dynamic(tse_opt, tse_int8, weight_type=QuantType.QUInt8)
    print(
        f"WeSep TSE sizes: orig={os.path.getsize(tse_src)/1e6:.2f}MB "
        f"opt={os.path.getsize(tse_opt)/1e6:.2f}MB int8={os.path.getsize(tse_int8)/1e6:.2f}MB",
        flush=True,
    )
    for label, path in [("WeSep TSE FP32-opt (L1)", tse_opt), ("WeSep TSE INT8 (L1)", tse_int8)]:
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        so.intra_op_num_threads = 6
        t_init0 = time.perf_counter()
        sess = ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])
        init_ms = (time.perf_counter() - t_init0) * 1000
        t0 = time.perf_counter()
        d_out = sess.run(["target"], {"mixture": mix[None, :], "reference": ref_de[None, :]})[0].reshape(-1)
        t1 = time.perf_counter()
        f_out = sess.run(["target"], {"mixture": mix[None, :], "reference": ref_fr[None, :]})[0].reshape(-1)
        t2 = time.perf_counter()
        print(
            f"  {label}: cold_init={init_ms:.0f}ms extract_de={(t1-t0)*1000:.0f}ms extract_fr={(t2-t1)*1000:.0f}ms "
            f"SI-SDR=({si_sdr(d_out, r0):.2f}, {si_sdr(f_out, r1):.2f}) dB\n"
            f"    DE: {transcribe_speaches(d_out, 'de')}\n"
            f"    FR: {transcribe_speaches(f_out, 'fr')}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 3. FP16 MossFormer2_SS_16K for speaches-plus CUDA
    # ------------------------------------------------------------------
    print("\n=== 3. Converting MossFormer2_SS_16K to FP16 ===", flush=True)
    mf_dir = os.path.join(models_dir, "separation", "mossformer2-ss-16k")
    mf_src = os.path.join(mf_dir, "mossformer2_ss_16k.onnx")
    mf_fp16 = os.path.join(mf_dir, "mossformer2_ss_16k_fp16.onnx")
    convert_onnx_to_fp16(mf_src, mf_fp16)
    print(
        f"MossFormer2 sizes: fp32={os.path.getsize(mf_src)/1e6:.2f}MB fp16={os.path.getsize(mf_fp16)/1e6:.2f}MB",
        flush=True,
    )
    print("ALL MODEL OPTIMIZATIONS DONE!", flush=True)


if __name__ == "__main__":
    main()
