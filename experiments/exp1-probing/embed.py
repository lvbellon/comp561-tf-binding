"""Exp 1, step 2: per-position embeddings from every layer of a DNA language model.

HyenaDNA is CAUSAL (left-to-right): the embedding at position i has only seen bases
<= i, but DNA shape at i depends on both sides. So each window is embedded twice:
  - forward strand: position p sees the left context
  - reverse complement: the same base (index W-1-p) sees the right context
and the two vectors are concatenated: [fwd | rc] (2 * d_model values per position).
probe.py reports fwd-only and fwd+rc, which shows how much the right context matters.

Only the 15 core positions are kept. Layer 0 is the token-embedding layer (no context),
a useful control.

Output: experiments/exp1-probing/cache/<model_tag>/layer_XX.npy   float16, shape (N, 15, 2*d_model)

Usage (from the repo root):
  python experiments/exp1-probing/embed.py --model LongSafari/hyenadna-medium-160k-seqlen-hf
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import ctcf_dataset as ds  # noqa: E402  (cache location)
CORE = 15


def reverse_complement(seq):
    return seq.translate(str.maketrans("ACGTNacgtn", "TGCANtgcan"))[::-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="LongSafari/hyenadna-medium-160k-seqlen-hf")
    ap.add_argument("--data", type=Path, default=ds.cache_dir(HERE) / "probe_data.npz")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="auto", help="cpu, cuda, mps or auto")
    ap.add_argument("--limit", type=int, default=None, help="only embed the first N sites (testing)")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    d = np.load(args.data)
    windows = list(d["windows"][: args.limit])
    context = int(d["context"])
    n, w_len = len(windows), len(windows[0])
    core_idx = context + np.arange(CORE)           # core positions in forward coordinates
    rc_idx = (w_len - 1) - core_idx                 # the same bases in the reverse complement

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True).to(device).eval()

    def hidden_states(seqs):
        ids = tok(seqs, add_special_tokens=False)["input_ids"]
        if any(len(x) != w_len for x in ids):
            raise RuntimeError("Tokenizer is not one token per base; positions would not align.")
        ids = torch.tensor(ids, device=device)
        out = model(input_ids=ids, output_hidden_states=True)
        if out.hidden_states is None:
            raise RuntimeError("Model did not return hidden states (output_hidden_states unsupported).")
        hs = list(out.hidden_states)
        # HyenaDNA returns [embedding, block 1..L, final LayerNorm(block L)]. The last entry is
        # block L again after a per-position LayerNorm, so drop it: layer index = block number.
        n_blocks = getattr(model.config, "n_layer", None)
        if n_blocks is not None and len(hs) == n_blocks + 2:
            hs = hs[:-1]
        return hs                                   # [embedding layer, block 1, ..., block L]

    tag = args.model.split("/")[-1]
    out_dir = ds.cache_dir(HERE) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = None

    with torch.inference_mode():
        for b in range(0, n, args.batch_size):
            batch = windows[b:b + args.batch_size]
            hs_f = hidden_states(batch)
            hs_r = hidden_states([reverse_complement(s) for s in batch])
            if arrays is None:
                n_layers, dim = len(hs_f), hs_f[0].shape[-1]
                arrays = [np.lib.format.open_memmap(out_dir / f"layer_{l:02d}.npy", mode="w+",
                                                    dtype=np.float16, shape=(n, CORE, 2 * dim))
                          for l in range(n_layers)]
                print(f"{args.model}: {n_layers - 1} blocks + embedding layer, d_model = {dim}, device = {device}")
            for l in range(len(hs_f)):
                f = hs_f[l][:, core_idx, :].float().cpu().numpy()
                r = hs_r[l][:, rc_idx, :].float().cpu().numpy()
                arrays[l][b:b + len(batch)] = np.concatenate([f, r], axis=-1).astype(np.float16)
            print(f"  embedded {min(b + args.batch_size, n)}/{n}", end="\r")

    for a in arrays:
        a.flush()
    (out_dir / "info.json").write_text(json.dumps(
        {"model": args.model, "n_sites": n, "n_layers": len(arrays), "d_model": dim, "context": context}, indent=2))
    print(f"\nSaved {len(arrays)} layer files to {out_dir}")


if __name__ == "__main__":
    main()
