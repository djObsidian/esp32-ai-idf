"""Export a trained PLE checkpoint to the flat model.bin the firmware mmaps.

Same format and quantization as esp32-ai/research/tinystories/export.py
(version 1, tied head, group-128 int4 + fp16 scales, ragged rows).

  python export_model.py --checkpoint runs/ple-xxx-s0.pt \
      --tokenizer data/tokenizer.json --out-dir artifacts/
"""

import argparse
import hashlib
import os
import struct
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from model import Config, TinyLM

MAGIC = 0x00454C50  # "PLE\0"
FORMAT_VERSION = 1
HEADER_BYTES = 56
FLAG_TIED_HEAD = 1 << 0
GROUP = 128


def quant_pack(w, group=GROUP):
    w = w.float()
    out_shape = w.shape
    x = w.reshape(-1, out_shape[-1])
    rows, cols = x.shape
    n_groups = (cols + group - 1) // group
    q = torch.zeros(rows, cols)
    dq = torch.zeros(rows, cols)
    scales = torch.zeros(rows, n_groups)
    for gi in range(n_groups):
        a, b = gi * group, min((gi + 1) * group, cols)
        seg = x[:, a:b]
        sc = (seg.abs().amax(dim=1, keepdim=True) / 7).clamp_min(1e-8)
        sc = sc.half().float()
        scales[:, gi] = sc.squeeze(1)
        qi = torch.clamp(torch.round(seg / sc), -7, 7)
        q[:, a:b] = qi
        dq[:, a:b] = qi * sc
    dq = dq.reshape(out_shape)

    codes = (q.to(torch.int16) + 8).to(torch.uint8).numpy()
    row_bytes = (cols + 1) // 2
    packed = np.zeros((rows, row_bytes), dtype=np.uint8)
    lo = codes[:, 0::2]
    hi = codes[:, 1::2]
    packed[:, : lo.shape[1]] = lo
    packed[:, : hi.shape[1]] |= (hi << 4)
    return packed.reshape(-1), scales.numpy().astype(np.float16).reshape(-1), dq


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out-dir", default="artifacts")
    args = ap.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = Config(**ck["cfg"])
    if cfg.arm != "ple":
        raise SystemExit(f"checkpoint is arm={cfg.arm}; this exporter writes PLE models")
    want = ck.get("tokenizer_sha256")
    got = hashlib.sha256(open(args.tokenizer, "rb").read()).hexdigest()
    if want is not None and want != got:
        raise SystemExit(f"tokenizer mismatch: {got[:16]}... vs checkpoint {want[:16]}...")
    model = TinyLM(cfg)
    model.load_state_dict(ck["state"])
    model.eval()

    plan = []
    sd = model.state_dict()

    def add(name, quant):
        plan.append((name, sd[name], quant))

    add("tok_emb.weight", True)
    add("ple_model_proj.weight", True)
    add("ple_proj_norm.weight", False)
    add("ple_table.weight", True)
    for i in range(cfg.n_layers):
        p = f"blocks.{i}."
        add(p + "attn_norm.weight", False)
        add(p + "attn.qkv.weight", True)
        add(p + "attn.proj.weight", True)
        add(p + "ffn_norm.weight", False)
        add(p + "ffn.gate.weight", True)
        add(p + "ffn.up.weight", True)
        add(p + "ffn.down.weight", True)
        add(p + "ple_gate.weight", True)
        add(p + "ple_proj.weight", True)
        add(p + "ple_norm.weight", False)
    add("out_norm.weight", False)

    dq_sd = {k: v.clone() for k, v in sd.items()}
    blobs = []
    for name, t, quant in plan:
        if quant:
            packed, scales, dq = quant_pack(t)
            dq_sd[name] = dq
            blobs.append(("Q", packed, scales))
        else:
            blobs.append(("F", t.contiguous().numpy().astype(np.float32), None))

    out_vocab = Tokenizer.from_file(args.tokenizer).get_vocab_size()
    if not 0 < out_vocab <= cfg.vocab_size:
        raise SystemExit(f"tokenizer has {out_vocab} entries, embedding {cfg.vocab_size} rows")
    print(f"input_vocab={cfg.vocab_size}  output_vocab={out_vocab}")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "model.bin"
    with open(path, "wb") as f:
        f.write(struct.pack("<IIII", MAGIC, FORMAT_VERSION, HEADER_BYTES, FLAG_TIED_HEAD))
        f.write(struct.pack("<II", cfg.vocab_size, out_vocab))
        for v in [cfg.d_model, cfg.n_layers, cfg.n_heads,
                  cfg.ffn_hidden, cfg.ple_dim, cfg.seq_len, GROUP]:
            f.write(struct.pack("<i", v))
        f.write(struct.pack("<f", cfg.rope_theta))
        for entry in blobs:
            if entry[0] == "Q":
                f.write(struct.pack("<i", GROUP))
                f.write(entry[1].tobytes())
                f.write(entry[2].tobytes())
            else:
                f.write(entry[1].tobytes())
    print(f"wrote {path}  ({os.path.getsize(path)/1e6:.2f} MB)  {len(plan)} tensors")

    if "head.weight" in dq_sd:
        dq_sd["head.weight"] = dq_sd["tok_emb.weight"]
    gold = TinyLM(cfg)
    gold.load_state_dict(dq_sd)
    gold.eval()
    prompt = [1, 500, 1000, 200, 42, 777, 13, 99]
    with torch.no_grad():
        logits, _ = gold(torch.tensor([prompt]))
    last = logits[0, -1].numpy().astype(np.float32)[:out_vocab]
    top5 = last.argsort()[-5:][::-1]
    print(f"golden: prompt={prompt}")
    print(f"golden: last-pos top5 token ids = {top5.tolist()}  "
          f"(paste into GOLDEN_TOP5 in main.c)")


if __name__ == "__main__":
    main()
