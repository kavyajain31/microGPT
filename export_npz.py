"""Convert a PyTorch checkpoint into a NumPy .npz file for the lightweight demo.

Example:
    python export_npz.py checkpoints/wide.pt demo/wide.npz
"""
import sys

import numpy as np
import torch

src = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/wide.pt"
dst = sys.argv[2] if len(sys.argv) > 2 else "demo/wide.npz"

ckpt = torch.load(src, map_location="cpu")
sd, cfg, chars = ckpt["model"], ckpt["config"], ckpt["chars"]
n = lambda t: t.detach().cpu().numpy().astype(np.float32)

out = {
    "tok": n(sd["token_embedding_table.weight"]),
    "pos": n(sd["position_embedding_table.weight"]),
    "lnf.w": n(sd["ln_f.weight"]), "lnf.b": n(sd["ln_f.bias"]),
    "head.w": n(sd["lm_head.weight"]).T.copy(), "head.b": n(sd["lm_head.bias"]),
    "chars": np.array(chars),
    "config": np.array([cfg["block_size"], cfg["n_embd"], cfg["n_head"], cfg["n_layer"]]),
}
for i in range(cfg["n_layer"]):
    p = f"blocks.{i}."
    # fuse the per-head q/k/v weights into one (n_embd x n_embd) matrix each
    for name, attr in (("wq", "query"), ("wk", "key"), ("wv", "value")):
        W = torch.cat([sd[f"{p}sa.heads.{h}.{attr}.weight"] for h in range(cfg["n_head"])], dim=0)
        out[f"b{i}.{name}"] = n(W).T.copy()
    out[f"b{i}.proj.w"] = n(sd[p + "sa.proj.weight"]).T.copy()
    out[f"b{i}.proj.b"] = n(sd[p + "sa.proj.bias"])
    out[f"b{i}.ff1.w"] = n(sd[p + "ffwd.net.0.weight"]).T.copy()
    out[f"b{i}.ff1.b"] = n(sd[p + "ffwd.net.0.bias"])
    out[f"b{i}.ff2.w"] = n(sd[p + "ffwd.net.2.weight"]).T.copy()
    out[f"b{i}.ff2.b"] = n(sd[p + "ffwd.net.2.bias"])
    for ln in ("ln1", "ln2"):
        out[f"b{i}.{ln}.w"] = n(sd[f"{p}{ln}.weight"])
        out[f"b{i}.{ln}.b"] = n(sd[f"{p}{ln}.bias"])

np.savez(dst, **out)
print(f"saved {dst}")
