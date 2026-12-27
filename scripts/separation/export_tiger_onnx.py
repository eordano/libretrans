#!/usr/bin/env python3
import json
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TIGER_SRC = os.path.join(SCRIPT_DIR, "tiger_src")
sys.path.insert(0, TIGER_SRC)

# Make tiger_src a clean importable package without full look2hear extras.
for init_p in [
    os.path.join(TIGER_SRC, "look2hear", "__init__.py"),
    os.path.join(TIGER_SRC, "look2hear", "models", "__init__.py"),
    os.path.join(TIGER_SRC, "look2hear", "layers", "__init__.py"),
]:
    if not os.path.exists(init_p):
        open(init_p, "w").close()

from look2hear.models.tiger import TIGER


class ExportableSTFT(nn.Module):
    def __init__(self, n_fft: int = 640, hop_length: int = 160):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_freqs = n_fft // 2 + 1
        win = torch.hann_window(n_fft, periodic=True, dtype=torch.float32)
        n = torch.arange(n_fft, dtype=torch.float32).unsqueeze(0)
        k = torch.arange(self.n_freqs, dtype=torch.float32).unsqueeze(1)
        angles = 2.0 * math.pi * k * n / n_fft
        cos_basis = torch.cos(angles) * win.unsqueeze(0)
        sin_basis = -torch.sin(angles) * win.unsqueeze(0)
        self.register_buffer("stft_kernel", torch.cat([cos_basis, sin_basis], dim=0).unsqueeze(1))

        # Exact inverse DFT basis matching torch.istft(center=True, normalized=False).
        scale = torch.full((self.n_freqs, 1), 2.0 / n_fft, dtype=torch.float32)
        scale[0, 0] = 1.0 / n_fft
        if n_fft % 2 == 0:
            scale[-1, 0] = 1.0 / n_fft
        inv_cos = torch.cos(angles) * scale * win.unsqueeze(0)
        inv_sin = -torch.sin(angles) * scale * win.unsqueeze(0)
        self.register_buffer("istft_kernel", torch.cat([inv_cos, inv_sin], dim=0).unsqueeze(1))
        self.register_buffer("win_sq", (win * win).view(1, 1, n_fft))

    def stft(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, T]
        pad = self.n_fft // 2
        x_pad = F.pad(x.unsqueeze(1), (pad, pad), mode="reflect")
        out = F.conv1d(x_pad, self.stft_kernel, stride=self.hop_length)
        real = out[:, : self.n_freqs, :]
        imag = out[:, self.n_freqs :, :]
        return real, imag

    def istft(self, real: torch.Tensor, imag: torch.Tensor, target_len: torch.Tensor) -> torch.Tensor:
        # real, imag: [B, F, Frames]
        ri = torch.cat([real, imag], dim=1)
        y = F.conv_transpose1d(ri, self.istft_kernel, stride=self.hop_length).squeeze(1)
        ones = torch.ones((1, 1, real.shape[-1]), dtype=real.dtype, device=real.device)
        win_sum = F.conv_transpose1d(ones, self.win_sq, stride=self.hop_length).squeeze(0).squeeze(0)
        y = y / win_sum.clamp_min(1e-8)
        pad = self.n_fft // 2
        return y[:, pad : pad + target_len]


def patch_uconv_for_onnx(model: nn.Module) -> None:
    """Keep exact adaptive_avg_pool1d parity while removing requires_grad=True allocation."""
    from look2hear.models.tiger import UConvBlock

    def clean_forward(self, x):
        residual = x
        output1 = self.proj_1x1(x)
        output = [self.spp_dw[0](output1)]
        for k in range(1, self.depth):
            output.append(self.spp_dw[k](output[-1]))
        target_t = output[-1].shape[-1]
        global_f = output[-1]
        for idx, fea in enumerate(output[:-1]):
            step = 1 << (self.depth - 1 - idx)
            # Match adaptive_avg_pool1d on stride-2 pyramid cleanly in ONNX (pure AvgPool1d + exact crop/pad).
            pooled = F.avg_pool1d(fea, kernel_size=step, stride=step, ceil_mode=True)
            global_f = global_f + pooled[:, :, :target_t]
        global_f = self.globalatt(global_f)
        x_fused = [self.loc_glo_fus[idx](output[idx], global_f) for idx in range(self.depth)]
        expanded = None
        for i in range(self.depth - 2, -1, -1):
            if i == self.depth - 2:
                expanded = self.last_layer[i](x_fused[i], x_fused[i - 1])
            else:
                expanded = self.last_layer[i](x_fused[i], expanded)
        return self.res_conv(expanded) + residual

    for m in model.modules():
        if isinstance(m, UConvBlock):
            m.forward = clean_forward.__get__(m, UConvBlock)


class ExportableTiger(nn.Module):
    def __init__(self, tiger: TIGER):
        super().__init__()
        self.tiger = tiger
        self.stft_op = ExportableSTFT(n_fft=tiger.win, hop_length=tiger.stride)
        self.band_width = list(tiger.band_width)
        self.nband = tiger.nband
        self.feature_dim = tiger.feature_dim
        self.num_output = tiger.num_output
        self.enc_dim = tiger.enc_dim

    def forward(self, mixture: torch.Tensor) -> torch.Tensor:
        # mixture: [1, T]
        nsample = mixture.shape[-1]
        spec_r, spec_i = self.stft_op.stft(mixture)  # [1, F, Frames]
        spec_ri = torch.stack([spec_r, spec_i], dim=1)  # [1, 2, F, Frames]

        subband_feature = []
        sub_r = []
        sub_i = []
        band_idx = 0
        for i, bw in enumerate(self.band_width):
            ri_b = spec_ri[:, :, band_idx : band_idx + bw, :].reshape(1, bw * 2, -1)
            subband_feature.append(self.tiger.BN[i](ri_b))
            sub_r.append(spec_r[:, band_idx : band_idx + bw, :])
            sub_i.append(spec_i[:, band_idx : band_idx + bw, :])
            band_idx += bw

        subband_feature_t = torch.stack(subband_feature, dim=1)  # [1, nband, N, Frames]
        sep_output = self.tiger.separator(subband_feature_t)  # [1, nband, N, Frames]

        est_r_list = []
        est_i_list = []
        for i, bw in enumerate(self.band_width):
            this_out = self.tiger.mask[i](sep_output[:, i]).view(1, 2, 2, self.num_output, bw, -1)
            this_mask = this_out[:, 0] * torch.sigmoid(this_out[:, 1])  # [1, 2, K, BW, Frames]
            mr = this_mask[:, 0]
            mi = this_mask[:, 1]
            mr = mr - (mr.sum(dim=1, keepdim=True) - 1.0) / float(self.num_output)
            mi = mi - mi.sum(dim=1, keepdim=True) / float(self.num_output)
            sr = sub_r[i].unsqueeze(1)
            si = sub_i[i].unsqueeze(1)
            est_r_list.append(sr * mr - si * mi)
            est_i_list.append(sr * mi + si * mr)

        full_r = torch.cat(est_r_list, dim=2).view(self.num_output, self.enc_dim, -1)
        full_i = torch.cat(est_i_list, dim=2).view(self.num_output, self.enc_dim, -1)
        wav = self.stft_op.istft(full_r, full_i, nsample)
        return wav.unsqueeze(0)  # [1, K, T]


def main():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    models_dir = os.environ.get("LIBRETRANS_MODELS_DIR", os.path.join(repo_root, "models"))
    model_dir = os.path.join(models_dir, "separation", "tiger-speech")
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    print("Loaded TIGER config:", cfg, flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tiger = TIGER(**cfg)
    sd = load_file(os.path.join(model_dir, "model.safetensors"))
    missing, unexpected = tiger.load_state_dict(sd, strict=True)
    print("Loaded TIGER safetensors: missing=", missing, "unexpected=", unexpected, "dev=", dev, flush=True)
    tiger.eval().to(dev)

    # Reference PyTorch output before patching
    torch.manual_seed(0)
    x_ref = (torch.randn(1, 16000, device=dev) * 0.1)
    with torch.no_grad():
        y_orig = tiger(x_ref.unsqueeze(1)).cpu()

    wrapper = ExportableTiger(tiger).eval().to(dev)
    with torch.no_grad():
        y_wrap_pre = wrapper(x_ref).cpu()
    print("Pre-patch wrapper max_diff vs orig TIGER:", (y_orig - y_wrap_pre).abs().max().item(), flush=True)

    patch_uconv_for_onnx(wrapper.tiger)
    with torch.no_grad():
        y_wrap_post = wrapper(x_ref).cpu()
    print("Post-patch wrapper max_diff vs orig TIGER:", (y_orig - y_wrap_post).abs().max().item(), flush=True)

    out_onnx = os.path.join(model_dir, "tiger_ss_16k.onnx")
    print("Exporting ONNX to", out_onnx, flush=True)
    x_export = torch.randn(1, 16000, device=dev) * 0.1
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (x_export,),
            out_onnx,
            input_names=["mixture"],
            output_names=["sources"],
            dynamic_axes={"mixture": {1: "num_samples"}, "sources": {2: "num_samples"}},
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    print(f"Exported {out_onnx} ({os.path.getsize(out_onnx)/1e6:.2f} MB)", flush=True)

    wrapper.to(dev)
    import onnxruntime as ort
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 6
    sess = ort.InferenceSession(out_onnx, sess_options=sess_opts, providers=["CPUExecutionProvider"])
    for dur_s in [1.0, 2.0, 3.0]:
        n = int(dur_s * 16000)
        x_t = torch.randn(1, n, device=dev) * 0.1
        with torch.no_grad():
            y_pt = wrapper(x_t).cpu().numpy()
        t0 = time.perf_counter()
        y_ort = sess.run(["sources"], {"mixture": x_t.cpu().numpy()})[0]
        dt = (time.perf_counter() - t0) * 1000
        diff = float(np.max(np.abs(y_pt - y_ort)))
        print(f"  ORT verify dur={dur_s:.2f}s shape={y_ort.shape} max_diff={diff:.6f} cpu_ms={dt:.1f}ms", flush=True)
        assert y_ort.shape == (1, 2, n), f"bad shape {y_ort.shape}"
        assert diff < 1e-3, f"diff too large: {diff}"

    print("TIGER ONNX EXPORT & VERIFICATION PASSED!", flush=True)


if __name__ == "__main__":
    main()
