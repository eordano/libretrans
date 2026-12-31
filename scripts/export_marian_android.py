#!/usr/bin/env python3
"""Export full ExecuTorch XNNPACK .pte MarianMT decoders + SentencePiece JSON vocab/pieces for Android.

Pairs directly with the verified ExecuTorch XNNPACK encoders:
  models/executorch/opus_mt_<src>_<tgt>_encoder.pte
  models/executorch/opus_mt_<src>_<tgt>_decoder.pte
  models/executorch/opus_mt_<src>_<tgt>_sp.json
"""

import argparse
import json
import math
import time
from pathlib import Path

import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
    XNNPACKQuantizer,
    get_symmetric_quantization_config,
)
from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower
from executorch.runtime import Runtime
from torchao.quantization import Int8DynActInt4WeightQuantizer
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
ET_DIR = ROOT / "models" / "executorch"
ENC_SEQ_LEN = 64
DEC_SEQ_LEN = 48

HF_REPO_OVERRIDES = {
    ("lt", "en"): "Helsinki-NLP/opus-mt-tc-big-lt-en",
    ("en", "lt"): "Helsinki-NLP/opus-mt-tc-big-en-lt",
}


def ensure_hf_checkpoint(src: str, tgt: str, hf_dir: Path):
    if (hf_dir / "config.json").exists() and (hf_dir / "source.spm").exists():
        return
    repo_id = HF_REPO_OVERRIDES.get((src, tgt), f"Helsinki-NLP/opus-mt-{src}-{tgt}")
    print(f"  downloading {repo_id} -> {hf_dir}", flush=True)
    hf_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(repo_id)
    tok.save_pretrained(str(hf_dir))
    model = AutoModelForSeq2SeqLM.from_pretrained(repo_id)
    model.save_pretrained(str(hf_dir))


class MarianStepDecoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.decoder = model.model.decoder
        self.lm_head = model.lm_head
        self.register_buffer("final_logits_bias", model.final_logits_bias)

    def forward(self, decoder_input_ids, encoder_hidden_states, encoder_attention_mask, step_index):
        out = self.decoder(
            input_ids=decoder_input_ids,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            use_cache=False,
            return_dict=True,
        )
        step_hidden = torch.index_select(out.last_hidden_state, 1, step_index)
        logits = self.lm_head(step_hidden) + self.final_logits_bias
        return logits.squeeze(1)


def extract_sp_json(hf_dir: Path, out_json: Path):
    cfg = json.loads((hf_dir / "config.json").read_text())
    vocab = json.loads((hf_dir / "vocab.json").read_text())

    src_sp = spm.SentencePieceProcessor()
    src_sp.load(str(hf_dir / "source.spm"))
    src_pieces = []
    for i in range(src_sp.get_piece_size()):
        piece = src_sp.id_to_piece(i)
        score = float(src_sp.get_score(i))
        if piece in vocab and not src_sp.is_control(i) and not src_sp.is_unknown(i):
            src_pieces.append([piece, int(vocab[piece]), round(score, 6)])

    id_to_token = {str(tid): tok for tok, tid in vocab.items()}

    payload = {
        "eos_token_id": int(cfg.get("eos_token_id", 0)),
        "pad_token_id": int(cfg.get("pad_token_id", 59513)),
        "decoder_start_token_id": int(cfg.get("decoder_start_token_id", cfg.get("pad_token_id", 59513))),
        "unk_token_id": int(vocab.get("<unk>", 1)),
        "enc_seq_len": ENC_SEQ_LEN,
        "dec_seq_len": DEC_SEQ_LEN,
        "source_pieces": src_pieces,
        "id_to_token": id_to_token,
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False))
    print(f"  wrote {out_json.name} ({out_json.stat().st_size // 1024} KB, {len(src_pieces)} pieces)", flush=True)


def export_pair(src: str, tgt: str, sample_text: str):
    hf_dir = ET_DIR / f"opus_mt_{src}_{tgt}_encoder_hf"
    enc_pte = ET_DIR / f"opus_mt_{src}_{tgt}_encoder.pte"
    dec_pte = ET_DIR / f"opus_mt_{src}_{tgt}_decoder.pte"
    sp_json = ET_DIR / f"opus_mt_{src}_{tgt}_sp.json"

    print(f"=== Exporting ExecuTorch XNNPACK decoder for {src}->{tgt} ===", flush=True)
    extract_sp_json(hf_dir, sp_json)

    model = AutoModelForSeq2SeqLM.from_pretrained(str(hf_dir)).float().eval().cpu()
    tok = AutoTokenizer.from_pretrained(str(hf_dir))
    wrapper = MarianStepDecoder(model).eval()

    d_model = int(model.config.d_model)
    pad_id = int(model.config.pad_token_id)
    start_id = int(model.config.decoder_start_token_id)
    eos_id = int(model.config.eos_token_id)

    dummy_dec_ids = torch.full((1, DEC_SEQ_LEN), pad_id, dtype=torch.long)
    dummy_dec_ids[0, 0] = start_id
    dummy_enc_hidden = torch.randn((1, ENC_SEQ_LEN, d_model), dtype=torch.float32)
    dummy_enc_mask = torch.ones((1, ENC_SEQ_LEN), dtype=torch.long)
    dummy_step = torch.tensor([0], dtype=torch.long)

    with torch.no_grad():
        ep = torch.export.export(
            wrapper,
            (dummy_dec_ids, dummy_enc_hidden, dummy_enc_mask, dummy_step),
        )
        edge = to_edge_transform_and_lower(
            ep,
            partitioner=[XnnpackPartitioner()],
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        )
        et_prog = edge.to_executorch()
        dec_pte.write_bytes(et_prog.buffer)

    print(f"  wrote {dec_pte.name} ({dec_pte.stat().st_size // (1024 * 1024)} MB)", flush=True)

    # Verify full ExecuTorch .pte encoder + .pte decoder end-to-end
    rt = Runtime.get()
    enc_m = rt.load_program(str(enc_pte)).load_method("forward")
    dec_m = rt.load_program(str(dec_pte)).load_method("forward")

    t0 = time.perf_counter()
    enc_in = tok(sample_text, return_tensors="pt", padding="max_length", truncation=True, max_length=ENC_SEQ_LEN)
    in_ids = enc_in["input_ids"].to(torch.long).contiguous()
    attn = enc_in["attention_mask"].to(torch.long).contiguous()
    hidden = enc_m.execute([in_ids, attn])[0].contiguous()

    dec_ids = torch.full((1, DEC_SEQ_LEN), pad_id, dtype=torch.long)
    dec_ids[0, 0] = start_id
    generated = []
    for step in range(DEC_SEQ_LEN - 1):
        logits = dec_m.execute([dec_ids, hidden, attn, torch.tensor([step], dtype=torch.long)])[0]
        next_id = int(torch.argmax(logits[0]).item())
        if next_id == eos_id:
            break
        generated.append(next_id)
        dec_ids[0, step + 1] = next_id

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    decoded = tok.decode(generated, skip_special_tokens=True).strip()
    print(f"  VERIFIED 100% EXECUTORCH .PTE ({src}->{tgt}) in {elapsed_ms} ms:", flush=True)
    print(f"    SRC: {sample_text}", flush=True)
    print(f"    TGT: {decoded}", flush=True)
    assert len(decoded) > 10, f"Translation too short for {src}->{tgt}: {decoded}"


class Fp16Embed(nn.Module):
    def __init__(self, emb, scale: float):
        super().__init__()
        self.register_buffer("w16", emb.weight.detach().to(torch.float16).contiguous())
        self.scale = scale

    def forward(self, ids):
        out = F.embedding(ids, self.w16).to(torch.float32)
        return out * self.scale if self.scale != 1.0 else out


class Int8Embed(nn.Module):
    def __init__(self, emb, scale: float):
        super().__init__()
        w = emb.weight.detach().to(torch.float32)
        max_abs = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        row_scale = (max_abs / 127.0) * scale
        q = torch.round(w / (max_abs / 127.0)).clamp(-127, 127).to(torch.int8).contiguous()
        self.register_buffer("w_i8", q)
        self.register_buffer("s_f16", row_scale.to(torch.float16).contiguous())

    def forward(self, ids):
        v = F.embedding(ids, self.w_i8).to(torch.float32)
        s = F.embedding(ids, self.s_f16).to(torch.float32)
        return v * s


class PrunedInt8Embed(nn.Module):
    def __init__(self, emb, kept_ids: list[int], scale: float):
        super().__init__()
        vocab_size = emb.weight.shape[0]
        remap = torch.zeros(vocab_size, dtype=torch.long)
        for new_i, old_i in enumerate(kept_ids):
            remap[old_i] = new_i
        w = emb.weight.detach().to(torch.float32)[kept_ids]
        max_abs = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        row_scale = (max_abs / 127.0) * scale
        q = torch.round(w / (max_abs / 127.0)).clamp(-127, 127).to(torch.int8).contiguous()
        self.register_buffer("remap", remap.unsqueeze(-1).contiguous())
        self.register_buffer("w_i8", q)
        self.register_buffer("s_f16", row_scale.to(torch.float16).contiguous())

    def forward(self, ids):
        compact = F.embedding(ids, self.remap).squeeze(-1)
        v = F.embedding(compact, self.w_i8).to(torch.float32)
        s = F.embedding(compact, self.s_f16).to(torch.float32)
        return v * s


class MarianEncoderWithCrossKV(nn.Module):
    def __init__(self, m, int8_embed: bool = False, src_ids: list[int] | None = None):
        super().__init__()
        cfg = m.config
        self.n_layers = int(cfg.decoder_layers)
        self.n_heads = int(cfg.decoder_attention_heads)
        self.head_dim = int(cfg.d_model) // self.n_heads
        self.encoder = m.model.encoder
        if src_ids is not None:
            self.encoder.embed_tokens = PrunedInt8Embed(self.encoder.embed_tokens, src_ids, 1.0)
        elif int8_embed:
            self.encoder.embed_tokens = Int8Embed(self.encoder.embed_tokens, 1.0)
        else:
            self.encoder.embed_tokens = Fp16Embed(self.encoder.embed_tokens, 1.0)
        self.cross_k = nn.ModuleList([layer.encoder_attn.k_proj for layer in m.model.decoder.layers])
        self.cross_v = nn.ModuleList([layer.encoder_attn.v_proj for layer in m.model.decoder.layers])

    def forward(self, input_ids, attention_mask):
        hid = self.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True).last_hidden_state
        ks, vs = [], []
        for l in range(self.n_layers):
            k = self.cross_k[l](hid).view(1, ENC_SEQ_LEN, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.cross_v[l](hid).view(1, ENC_SEQ_LEN, self.n_heads, self.head_dim).transpose(1, 2)
            ks.append(k)
            vs.append(v)
        return torch.cat(ks, dim=0), torch.cat(vs, dim=0)


class MarianKVStepDecoder(nn.Module):
    def __init__(self, m, int8_embed: bool = False, tgt_ids: list[int] | None = None, top_k: int = 0):
        super().__init__()
        cfg = m.config
        dec = m.model.decoder
        self.n_layers = int(cfg.decoder_layers)
        self.n_heads = int(cfg.decoder_attention_heads)
        self.d_model = int(cfg.d_model)
        self.head_dim = self.d_model // self.n_heads
        self.top_k = top_k
        emb_scale = math.sqrt(self.d_model) if getattr(cfg, "scale_embedding", True) else 1.0
        if tgt_ids is not None:
            self.embed_tokens = PrunedInt8Embed(dec.embed_tokens, tgt_ids, emb_scale)
        elif int8_embed:
            self.embed_tokens = Int8Embed(dec.embed_tokens, emb_scale)
        else:
            self.embed_tokens = Fp16Embed(dec.embed_tokens, emb_scale)
        self.register_buffer("embed_positions", dec.embed_positions.weight.detach().clone()[:DEC_SEQ_LEN])
        self.layers = nn.ModuleList()
        for layer in dec.layers:
            self.layers.append(
                nn.ModuleDict(
                    {
                        "sq": layer.self_attn.q_proj,
                        "sk": layer.self_attn.k_proj,
                        "sv": layer.self_attn.v_proj,
                        "so": layer.self_attn.out_proj,
                        "sln": layer.self_attn_layer_norm,
                        "cq": layer.encoder_attn.q_proj,
                        "co": layer.encoder_attn.out_proj,
                        "cln": layer.encoder_attn_layer_norm,
                        "fc1": layer.fc1,
                        "fc2": layer.fc2,
                        "fln": layer.final_layer_norm,
                    }
                )
            )
        self.act = dec.layers[0].activation_fn
        if tgt_ids is not None:
            self.lm_head = nn.Linear(self.d_model, len(tgt_ids), bias=False)
            self.lm_head.weight = nn.Parameter(m.lm_head.weight.detach()[tgt_ids].clone())
            self.register_buffer("final_logits_bias", m.final_logits_bias.detach()[:, tgt_ids].clone())
            self.register_buffer("tgt_id_map", torch.tensor(tgt_ids, dtype=torch.long).unsqueeze(-1).contiguous())
        else:
            self.lm_head = nn.Linear(self.d_model, int(cfg.vocab_size), bias=False)
            self.lm_head.weight = nn.Parameter(m.lm_head.weight.detach().clone())
            self.register_buffer("final_logits_bias", m.final_logits_bias.detach().clone())
            self.tgt_id_map = None
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.register_buffer("pos_arange", torch.arange(DEC_SEQ_LEN, dtype=torch.long))

    def forward(self, token_id, step_idx, cross_k, cross_v, enc_mask, self_k_cache, self_v_cache):
        x = self.embed_tokens(token_id) + F.embedding(step_idx, self.embed_positions).unsqueeze(0)
        self_mask = torch.where(self.pos_arange <= step_idx, 0.0, -1e4).view(1, 1, 1, DEC_SEQ_LEN)
        cross_mask = torch.where(enc_mask > 0, 0.0, -1e4).view(1, 1, 1, ENC_SEQ_LEN)
        slot_mask = (self.pos_arange == step_idx).to(torch.float32).view(1, 1, DEC_SEQ_LEN, 1)

        new_ks, new_vs = [], []
        for l in range(self.n_layers):
            ly = self.layers[l]
            res = x
            q = ly["sq"](x).view(1, 1, self.n_heads, self.head_dim).transpose(1, 2) * self.scale
            k_new = ly["sk"](x).view(1, 1, self.n_heads, self.head_dim).transpose(1, 2)
            v_new = ly["sv"](x).view(1, 1, self.n_heads, self.head_dim).transpose(1, 2)
            k_cur = self_k_cache[l : l + 1] * (1.0 - slot_mask) + k_new * slot_mask
            v_cur = self_v_cache[l : l + 1] * (1.0 - slot_mask) + v_new * slot_mask
            new_ks.append(k_cur)
            new_vs.append(v_cur)
            attn_w = torch.softmax(torch.matmul(q, k_cur.transpose(-1, -2)) + self_mask, dim=-1)
            attn_o = torch.matmul(attn_w, v_cur).transpose(1, 2).reshape(1, 1, self.d_model)
            x = ly["sln"](res + ly["so"](attn_o))

            res = x
            cq = ly["cq"](x).view(1, 1, self.n_heads, self.head_dim).transpose(1, 2) * self.scale
            c_w = torch.softmax(torch.matmul(cq, cross_k[l : l + 1].transpose(-1, -2)) + cross_mask, dim=-1)
            c_o = torch.matmul(c_w, cross_v[l : l + 1]).transpose(1, 2).reshape(1, 1, self.d_model)
            x = ly["cln"](res + ly["co"](c_o))

            res = x
            x = ly["fln"](res + ly["fc2"](self.act(ly["fc1"](x))))

        logits = (self.lm_head(x) + self.final_logits_bias).squeeze(1)
        if self.top_k > 0:
            lse = torch.logsumexp(logits, dim=-1, keepdim=True)
            top_vals, top_idx = torch.topk(logits, self.top_k, dim=-1)
            top_lps = top_vals - lse
            if self.tgt_id_map is not None:
                top_idx = F.embedding(top_idx, self.tgt_id_map).squeeze(-1)
            return top_idx, top_lps, torch.cat(new_ks, dim=0), torch.cat(new_vs, dim=0)
        return logits, torch.cat(new_ks, dim=0), torch.cat(new_vs, dim=0)


def export_pair_kv_int8(src: str, tgt: str, sample_text: str):
    hf_dir = ET_DIR / f"opus_mt_{src}_{tgt}_encoder_hf"
    enc_pte = ET_DIR / f"opus_mt_{src}_{tgt}_enc_kv_int8.pte"
    dec_pte = ET_DIR / f"opus_mt_{src}_{tgt}_dec_kv_int8.pte"
    sp_json = ET_DIR / f"opus_mt_{src}_{tgt}_sp.json"

    print(f"=== Exporting KV-Cache INT8 XNNPACK MarianMT for {src}->{tgt} ===", flush=True)
    extract_sp_json(hf_dir, sp_json)

    model = AutoModelForSeq2SeqLM.from_pretrained(str(hf_dir)).float().eval().cpu()
    tok = AutoTokenizer.from_pretrained(str(hf_dir))
    cfg = model.config
    n_layers = int(cfg.decoder_layers)
    n_heads = int(cfg.decoder_attention_heads)
    head_dim = int(cfg.d_model) // n_heads
    start_id = int(cfg.decoder_start_token_id)
    eos_id = int(cfg.eos_token_id)

    def quant_lower(mod, inputs, out_path: Path):
        q = XNNPACKQuantizer()
        q.set_global(get_symmetric_quantization_config(is_per_channel=True, is_dynamic=True))
        with torch.no_grad():
            ep = torch.export.export(mod, inputs)
            prepared = prepare_pt2e(ep.module(), q)
            prepared(*inputs)
            converted = convert_pt2e(prepared)
            ep2 = torch.export.export(converted, inputs)
            edge = to_edge_transform_and_lower(
                ep2,
                partitioner=[XnnpackPartitioner()],
                compile_config=EdgeCompileConfig(_check_ir_validity=False),
            )
            out_path.write_bytes(edge.to_executorch().buffer)
        print(f"  wrote {out_path.name} ({out_path.stat().st_size / (1024 * 1024):.1f} MB)", flush=True)

    enc_in = tok(sample_text, return_tensors="pt", padding="max_length", truncation=True, max_length=ENC_SEQ_LEN)
    in_ids = enc_in["input_ids"].to(torch.long).contiguous()
    attn = enc_in["attention_mask"].to(torch.long).contiguous()

    quant_lower(MarianEncoderWithCrossKV(model).eval(), (in_ids, attn), enc_pte)

    ck0 = torch.randn(n_layers, n_heads, ENC_SEQ_LEN, head_dim)
    cv0 = torch.randn(n_layers, n_heads, ENC_SEQ_LEN, head_dim)
    sk0 = torch.zeros(n_layers, n_heads, DEC_SEQ_LEN, head_dim)
    sv0 = torch.zeros(n_layers, n_heads, DEC_SEQ_LEN, head_dim)
    quant_lower(
        MarianKVStepDecoder(model).eval(),
        (torch.tensor([[start_id]], dtype=torch.long), torch.tensor([0], dtype=torch.long), ck0, cv0, attn, sk0, sv0),
        dec_pte,
    )

    rt = Runtime.get()
    enc_m = rt.load_program(str(enc_pte)).load_method("forward")
    dec_m = rt.load_program(str(dec_pte)).load_method("forward")
    t0 = time.perf_counter()
    ck, cv = enc_m.execute([in_ids, attn])
    sk = torch.zeros(n_layers, n_heads, DEC_SEQ_LEN, head_dim)
    sv = torch.zeros(n_layers, n_heads, DEC_SEQ_LEN, head_dim)
    cur = torch.tensor([[start_id]], dtype=torch.long)
    generated = []
    for step in range(DEC_SEQ_LEN - 1):
        logits, sk, sv = dec_m.execute([cur, torch.tensor([step], dtype=torch.long), ck, cv, attn, sk, sv])
        next_id = int(torch.argmax(logits[0]).item())
        if next_id == eos_id:
            break
        generated.append(next_id)
        cur = torch.tensor([[next_id]], dtype=torch.long)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    decoded = tok.decode(generated, skip_special_tokens=True).strip()
    print(f"  VERIFIED KV-INT8 .PTE ({src}->{tgt}) in {elapsed_ms} ms: {decoded}", flush=True)
    assert len(decoded) > 5, f"Translation too short for {src}->{tgt}: {decoded}"


def export_pair_kv_int4(src: str, tgt: str, sample_text: str):
    hf_dir = ET_DIR / f"opus_mt_{src}_{tgt}_encoder_hf"
    enc_pte = ET_DIR / f"opus_mt_{src}_{tgt}_enc_kv_int4.pte"
    dec_pte = ET_DIR / f"opus_mt_{src}_{tgt}_dec_kv_int4.pte"
    sp_json = ET_DIR / f"opus_mt_{src}_{tgt}_sp.json"

    print(f"=== Exporting Target-Pruned KV-Cache 8da4w INT4 + Int8Embed + TopK(4) MarianMT for {src}->{tgt} ===", flush=True)
    ensure_hf_checkpoint(src, tgt, hf_dir)
    extract_sp_json(hf_dir, sp_json)

    vocab = json.loads((hf_dir / "vocab.json").read_text())
    model = AutoModelForSeq2SeqLM.from_pretrained(str(hf_dir)).float().eval().cpu()
    tok = AutoTokenizer.from_pretrained(str(hf_dir))
    cfg = model.config
    n_layers = int(cfg.decoder_layers)
    n_heads = int(cfg.decoder_attention_heads)
    head_dim = int(cfg.d_model) // n_heads
    start_id = int(cfg.decoder_start_token_id)
    eos_id = int(cfg.eos_token_id)
    specials = {eos_id, int(cfg.pad_token_id), start_id, int(vocab.get("<unk>", 1))}

    def spm_vocab_ids(spm_file: Path) -> list[int]:
        sp = spm.SentencePieceProcessor()
        sp.load(str(spm_file))
        ids = set(specials)
        for i in range(sp.get_piece_size()):
            p = sp.id_to_piece(i)
            if p in vocab:
                ids.add(int(vocab[p]))
        return sorted(ids)

    src_ids = spm_vocab_ids(hf_dir / "source.spm")
    tgt_ids = spm_vocab_ids(hf_dir / "target.spm")
    print(f"  pruned vocab: src={len(src_ids)}, tgt={len(tgt_ids)} (full={cfg.vocab_size})", flush=True)

    def quant_lower_int4(mod, inputs, out_path: Path):
        q = Int8DynActInt4WeightQuantizer(groupsize=32)
        mq = q.quantize(mod)
        with torch.no_grad():
            ep = torch.export.export(mq, inputs)
            edge = to_edge_transform_and_lower(
                ep,
                partitioner=[XnnpackPartitioner()],
                compile_config=EdgeCompileConfig(_check_ir_validity=False),
            )
            out_path.write_bytes(edge.to_executorch().buffer)
        print(f"  wrote {out_path.name} ({out_path.stat().st_size / (1024 * 1024):.1f} MB)", flush=True)

    enc_in = tok(sample_text, return_tensors="pt", padding="max_length", truncation=True, max_length=ENC_SEQ_LEN)
    in_ids = enc_in["input_ids"].to(torch.long).contiguous()
    attn = enc_in["attention_mask"].to(torch.long).contiguous()

    quant_lower_int4(MarianEncoderWithCrossKV(model, int8_embed=True, src_ids=src_ids).eval(), (in_ids, attn), enc_pte)

    ck0 = torch.randn(n_layers, n_heads, ENC_SEQ_LEN, head_dim)
    cv0 = torch.randn(n_layers, n_heads, ENC_SEQ_LEN, head_dim)
    sk0 = torch.zeros(n_layers, n_heads, DEC_SEQ_LEN, head_dim)
    sv0 = torch.zeros(n_layers, n_heads, DEC_SEQ_LEN, head_dim)
    quant_lower_int4(
        MarianKVStepDecoder(model, int8_embed=True, tgt_ids=tgt_ids, top_k=4).eval(),
        (torch.tensor([[start_id]], dtype=torch.long), torch.tensor([0], dtype=torch.long), ck0, cv0, attn, sk0, sv0),
        dec_pte,
    )

    rt = Runtime.get()
    enc_m = rt.load_program(str(enc_pte)).load_method("forward")
    dec_m = rt.load_program(str(dec_pte)).load_method("forward")
    t0 = time.perf_counter()
    ck, cv = enc_m.execute([in_ids, attn])
    sk = torch.zeros(n_layers, n_heads, DEC_SEQ_LEN, head_dim)
    sv = torch.zeros(n_layers, n_heads, DEC_SEQ_LEN, head_dim)
    cur = torch.tensor([[start_id]], dtype=torch.long)
    generated = []
    for step in range(DEC_SEQ_LEN - 1):
        top_ids, _top_lps, sk, sv = dec_m.execute([cur, torch.tensor([step], dtype=torch.long), ck, cv, attn, sk, sv])
        next_id = int(top_ids[0, 0].item())
        if next_id == eos_id:
            break
        generated.append(next_id)
        cur = torch.tensor([[next_id]], dtype=torch.long)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    decoded = tok.decode(generated, skip_special_tokens=True).strip()
    print(f"  VERIFIED PRUNED KV-INT4-TOPK .PTE ({src}->{tgt}) in {elapsed_ms} ms: {decoded}", flush=True)
    assert len(decoded) > 5, f"Translation too short for {src}->{tgt}: {decoded}"


def main():
    global ET_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--kv-int8", action="store_true", help="Export 1-token KV-cached INT8 + FP16-embed .pte")
    parser.add_argument("--kv-int4", action="store_true", help="Export 1-token KV-cached 8da4w INT4 + Int8-embed .pte")
    parser.add_argument("--out-dir", type=Path, default=None, help="Override output directory for .pte and HF cache")
    parser.add_argument("--pairs", nargs="*", default=["de:en", "es:en", "es:de", "fr:en"])
    args = parser.parse_args()
    if args.out_dir is not None:
        ET_DIR = args.out_dir
        ET_DIR.mkdir(parents=True, exist_ok=True)
    samples = {
        ("de", "en"): "Das Café ist direkt gegenüber geöffnet, also können wir drinnen warten, bis alle ankommen.",
        ("en", "de"): "The cafe is open right across the street, so we can wait inside until everyone arrives.",
        ("es", "en"): "El café está abierto enfrente, así que podemos esperar dentro hasta que lleguen todos.",
        ("es", "de"): "El café está abierto enfrente, así que podemos esperar dentro hasta que lleguen todos.",
        ("fr", "en"): "Le café est ouvert juste en face, nous pouvons donc attendre à l'intérieur.",
        ("en", "fr"): "The cafe is open right across the street, so we can wait inside until everyone arrives.",
        ("en", "es"): "The cafe is open right across the street, so we can wait inside until everyone arrives.",
        ("ru", "en"): "Доброе утро, кафе открыто прямо напротив, мы можем подождать внутри.",
        ("en", "ru"): "Good morning, the cafe is open right across the street, so we can wait inside.",
        ("lt", "en"): "Labas rytas, kavinė atidaryta tiesiai priešais, galime palaukti viduje.",
        ("en", "lt"): "Good morning, the cafe is open right across the street, so we can wait inside.",
        ("it", "en"): "Buongiorno, il bar è aperto proprio di fronte, possiamo aspettare dentro.",
        ("en", "it"): "Good morning, the cafe is open right across the street, so we can wait inside.",
    }
    for spec in args.pairs:
        src, tgt = spec.split(":")
        sample = samples.get((src, tgt), "Hello everyone, let us meet inside.")
        if args.kv_int4:
            export_pair_kv_int4(src, tgt, sample)
        elif args.kv_int8:
            export_pair_kv_int8(src, tgt, sample)
        else:
            export_pair(src, tgt, sample)


if __name__ == "__main__":
    main()
