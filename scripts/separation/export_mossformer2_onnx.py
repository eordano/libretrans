#!/usr/bin/env python3
"""Export official Alibaba MossFormer2_SS_16K checkpoint directly to ONNX (zero torchaudio)."""
import argparse
from pathlib import Path
import importlib.util
import os
import sys
import time
import types
import numpy as np
import torch
import torch.nn as nn


def load_mossformer2_class():
    cv_root = os.environ.get("CLEARVOICE_ROOT")
    if not cv_root:
        spec_root = importlib.util.find_spec("clearvoice")
        if spec_root and spec_root.submodule_search_locations:
            cv_root = list(spec_root.submodule_search_locations)[0]
    if not cv_root:
        raise RuntimeError("Set CLEARVOICE_ROOT or install clearvoice into the active Python environment")
    mod_dir = os.path.join(cv_root, "models", "mossformer2_ss")
    # Stub package hierarchy so importing mossformer2_ss does NOT trigger clearvoice/__init__.py -> torchaudio.
    for pkg_name, pkg_path in [
        ("clearvoice", cv_root),
        ("clearvoice.models", os.path.join(cv_root, "models")),
        ("clearvoice.models.mossformer2_ss", mod_dir),
    ]:
        if pkg_name not in sys.modules:
            m = types.ModuleType(pkg_name)
            m.__path__ = [pkg_path]
            sys.modules[pkg_name] = m
    spec = importlib.util.spec_from_file_location(
        "clearvoice.models.mossformer2_ss.mossformer2",
        os.path.join(mod_dir, "mossformer2.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.MossFormer2_SS_16K


class ExportableMossFormer2(nn.Module):
    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, mixture: torch.Tensor) -> torch.Tensor:
        out = self.inner(mixture)
        if isinstance(out, (list, tuple)):
            return torch.stack(out, dim=1)
        if out.ndim == 3 and out.shape[-1] == 2:
            return out.transpose(1, 2).contiguous()
        return out


def main():
    repo_root = Path(__file__).resolve().parent.parent.parent
    models_dir = Path(os.environ.get("LIBRETRANS_MODELS_DIR", repo_root / "models"))
    ckpt_path = str(models_dir / "separation" / "mossformer2-ss-16k" / "last_best_checkpoint.pt")
    out_onnx = str(models_dir / "separation" / "mossformer2-ss-16k" / "mossformer2_ss_16k.onnx")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MossFormer2Cls = load_mossformer2_class()
    args = argparse.Namespace(
        num_spks=2,
        encoder_kernel_size=16,
        encoder_embedding_dim=512,
        mossformer_sequence_dim=512,
        num_mossformer_layer=24,
    )
    wrapper_obj = MossFormer2Cls(args)
    model = wrapper_obj.model

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    cleaned_sd = {}
    for k, v in sd.items():
        nk = k[7:] if k.startswith("module.") else k
        if nk.startswith("model."):
            nk = nk[6:]
        cleaned_sd[nk] = v
    missing, unexpected = model.load_state_dict(cleaned_sd, strict=True)
    print("Loaded MossFormer2_SS_16K weights: missing=", missing, "unexpected=", unexpected, "dev=", dev, flush=True)
    model.eval()

    exp = ExportableMossFormer2(model).eval().to(dev)
    torch.manual_seed(0)
    x = torch.randn(1, 16000, device=dev) * 0.1
    with torch.no_grad():
        y_pt = exp(x)
    print("PyTorch CUDA forward ok:", y_pt.shape, "rms:", float(y_pt.pow(2).mean().sqrt()), flush=True)

    print("Exporting ONNX to", out_onnx, flush=True)
    with torch.no_grad():
        torch.onnx.export(
            exp,
            (x,),
            out_onnx,
            input_names=["mixture"],
            output_names=["sources"],
            dynamic_axes={"mixture": {1: "num_samples"}, "sources": {2: "num_samples"}},
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    print(f"Exported {out_onnx} ({os.path.getsize(out_onnx)/1e6:.2f} MB)", flush=True)

    import onnxruntime as ort
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 8
    sess = ort.InferenceSession(out_onnx, sess_options=sess_opts, providers=["CPUExecutionProvider"])
    for n in [8000, 16000]:
        xt = torch.randn(1, n, device=dev) * 0.1
        with torch.no_grad():
            yt = exp(xt).cpu().numpy()
        t0 = time.perf_counter()
        yo = sess.run(["sources"], {"mixture": xt.cpu().numpy()})[0]
        dt = (time.perf_counter() - t0) * 1000
        diff = float(np.max(np.abs(yt - yo)))
        print(f"  ORT verify n={n} shape={yo.shape} max_diff={diff:.6f} cpu_ms={dt:.1f}ms", flush=True)
        assert yo.shape == (1, 2, n), f"bad shape {yo.shape}"
        assert diff < 1e-2, f"diff too large: {diff}"

    print("MOSSFORMER2 ONNX EXPORT & VERIFICATION PASSED!", flush=True)


if __name__ == "__main__":
    main()
