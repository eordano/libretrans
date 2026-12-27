import os
from pathlib import Path

import torch
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.exir import to_edge_transform_and_lower
from executorch.runtime import Runtime
from transformers import AutoModelForSeq2SeqLM, AutoModelForSpeechSeq2Seq, AutoProcessor, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(os.environ.get("LIBRETRANS_PTE_DIR", REPO_ROOT / "models" / "executorch"))
OUT_DIR.mkdir(parents=True, exist_ok=True)


class MarianEncoderWrapper(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state


def export_marian_encoder(repo_id: str, pte_name: str, seq_len: int = 64):
    pte_path = OUT_DIR / pte_name
    local_dir = OUT_DIR / pte_name.replace(".pte", "_hf")
    print(f"Exporting {repo_id} -> {pte_path} ...")
    tok = AutoTokenizer.from_pretrained(repo_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(repo_id).eval().cpu()
    local_dir.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(local_dir)
    model.save_pretrained(local_dir)

    wrapper = MarianEncoderWrapper(model.get_encoder()).eval()
    sample_ids = torch.ones((1, seq_len), dtype=torch.long)
    sample_mask = torch.ones((1, seq_len), dtype=torch.long)
    ep = torch.export.export(wrapper, (sample_ids, sample_mask))
    et = to_edge_transform_and_lower(ep, partitioner=[XnnpackPartitioner()]).to_executorch()
    pte_path.write_bytes(et.buffer)

    rt = Runtime.get()
    prog = rt.load_program(str(pte_path))
    out = prog.load_method("forward").execute([sample_ids, sample_mask])[0]
    with torch.no_grad():
        ref = wrapper(sample_ids, sample_mask)
    max_diff = float((out - ref).abs().max().item())
    print(
        f"  VERIFIED {pte_name}: size={pte_path.stat().st_size // (1024*1024)}MB "
        f"shape={tuple(out.shape)} max_diff={max_diff:.5f}"
    )


def cache_moonshine():
    for repo in ["UsefulSensors/moonshine-tiny", "UsefulSensors/moonshine-base"]:
        target = OUT_DIR / repo.split("/")[-1]
        if target.exists():
            print(f"Already cached {target}")
            continue
        print(f"Downloading {repo} -> {target} ...")
        proc = AutoProcessor.from_pretrained(repo)
        mdl = AutoModelForSpeechSeq2Seq.from_pretrained(repo).eval().cpu()
        target.mkdir(parents=True, exist_ok=True)
        proc.save_pretrained(target)
        mdl.save_pretrained(target)
        print(f"  CACHED {target}")


if __name__ == "__main__":
    export_marian_encoder("Helsinki-NLP/opus-mt-fr-en", "opus_mt_fr_en_encoder.pte", seq_len=64)
    export_marian_encoder("Helsinki-NLP/opus-mt-en-es", "opus_mt_en_es_encoder.pte", seq_len=64)
    cache_moonshine()
    print("ALL_EXECUTORCH_EXPORTS_OK")
