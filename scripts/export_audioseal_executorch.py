#!/usr/bin/env python3
"""Export Meta AudioSeal 16-bit generator (MIT) to ExecuTorch XNNPACK (.pte) for Android.

Uses a fixed 1-second 16 kHz window (16,000 samples) + 16-bit integer message tensor
so Android can apply Split-Band Post-HRTF watermarking on 48 kHz stereo output without
smearing HRTF phase, colliding overlapping tracks, or truncating 8-24 kHz highs.
"""

import time
from pathlib import Path

import audioseal
import torch
import torch.nn as nn
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.exir import to_edge_transform_and_lower
from executorch.runtime import Runtime

CHUNK_SAMPLES = 16000


class AudioSealChunkWrapper(nn.Module):
    def __init__(self, generator: nn.Module):
        super().__init__()
        self.generator = generator

    def forward(self, wav16k: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        return self.generator.get_watermark(wav16k, sample_rate=16000, message=message)


def remove_weight_norms(module: nn.Module) -> None:
    for m in module.modules():
        try:
            torch.nn.utils.remove_weight_norm(m)
        except ValueError:
            pass


def main() -> None:
    out_dir = Path("models/executorch")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pte = out_dir / "audioseal_generator.pte"

    print("Loading Meta AudioSeal 16-bit generator (MIT)...", flush=True)
    gen = audioseal.AudioSeal.load_generator("audioseal_wm_16bits").eval()
    remove_weight_norms(gen)
    wrapper = AudioSealChunkWrapper(gen).eval()

    example_wav = torch.randn(1, 1, CHUNK_SAMPLES, dtype=torch.float32) * 0.1
    example_msg = torch.tensor([[1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1]], dtype=torch.int64)

    with torch.no_grad():
        ref_wm = wrapper(example_wav, example_msg)
    print(f"PyTorch reference watermark shape={tuple(ref_wm.shape)} max={ref_wm.abs().max().item():.4f}", flush=True)

    print("Exporting & lowering to ExecuTorch XNNPACK...", flush=True)
    t0 = time.monotonic()
    ep = torch.export.export(wrapper, (example_wav, example_msg))
    et_prog = to_edge_transform_and_lower(ep, partitioner=[XnnpackPartitioner()]).to_executorch()
    out_pte.write_bytes(et_prog.buffer)
    print(f"Wrote {out_pte} ({out_pte.stat().st_size / 1e6:.1f} MB) in {time.monotonic() - t0:.1f}s", flush=True)

    # Verify with ExecuTorch Runtime + official Meta AudioSeal detector
    rt = Runtime.get()
    prog = rt.load_program(out_pte)
    method = prog.load_method("forward")
    t1 = time.monotonic()
    et_wm = method.execute([example_wav, example_msg])[0]
    et_ms = (time.monotonic() - t1) * 1000.0
    max_diff = (et_wm - ref_wm).abs().max().item()

    det = audioseal.AudioSeal.load_detector("audioseal_detector_16bits").eval()
    with torch.no_grad():
        prob, pred = det.detect_watermark(example_wav + et_wm, 16000)
    bit_acc = (pred == example_msg.to(torch.int32)).float().mean().item()
    print(
        f"VERIFIED ExecuTorch .pte AudioSeal: {et_ms:.1f}ms/1s-chunk "
        f"max_diff={max_diff:.5f} det_prob={float(prob):.4f} bit_acc={bit_acc:.4f}",
        flush=True,
    )
    assert float(prob) > 0.95 and bit_acc >= 0.99, "AudioSeal .pte verification failed!"


if __name__ == "__main__":
    main()
