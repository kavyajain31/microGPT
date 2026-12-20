"""Pure-NumPy inference for the trained GPT (no PyTorch needed), so the demo is light to deploy."""
import numpy as np


def _layer_norm(x, w, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def _softmax(x):
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


class NumpyGPT:
    def __init__(self, path):
        d = np.load(path)
        self.w = {k: d[k] for k in d.files}
        self.chars = [str(c) for c in d["chars"]]
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.block_size, self.n_embd, self.n_head, self.n_layer = (int(v) for v in d["config"])
        self.n_params = sum(v.size for k, v in self.w.items() if k not in ("chars", "config"))

    def next_logits(self, idx):
        """Logits for the character that follows the sequence idx (a list of ints)."""
        w, T = self.w, len(idx)
        hs = self.n_embd // self.n_head
        x = w["tok"][idx] + w["pos"][:T]                       # (T, C)
        causal = np.triu(np.ones((T, T), dtype=bool), k=1)      # True = future position

        for i in range(self.n_layer):
            p = f"b{i}."
            h = _layer_norm(x, w[p + "ln1.w"], w[p + "ln1.b"])
            q = (h @ w[p + "wq"]).reshape(T, self.n_head, hs).transpose(1, 0, 2)
            k = (h @ w[p + "wk"]).reshape(T, self.n_head, hs).transpose(1, 0, 2)
            v = (h @ w[p + "wv"]).reshape(T, self.n_head, hs).transpose(1, 0, 2)
            att = q @ k.transpose(0, 2, 1) * hs ** -0.5          # (heads, T, T)
            att = _softmax(np.where(causal, -np.inf, att))
            out = (att @ v).transpose(1, 0, 2).reshape(T, self.n_embd)
            x = x + out @ w[p + "proj.w"] + w[p + "proj.b"]

            h = _layer_norm(x, w[p + "ln2.w"], w[p + "ln2.b"])
            h = np.maximum(h @ w[p + "ff1.w"] + w[p + "ff1.b"], 0)
            x = x + h @ w[p + "ff2.w"] + w[p + "ff2.b"]

        last = _layer_norm(x[-1], w["lnf.w"], w["lnf.b"])
        return last @ w["head.w"] + w["head.b"]

    def stream(self, prompt, max_new_tokens=300, temperature=0.8, seed=None):
        """Yield generated characters one at a time (the prompt itself is not yielded)."""
        rng = np.random.default_rng(seed)
        idx = [self.stoi[c] for c in prompt if c in self.stoi] or [0]  # unseen characters are dropped
        for _ in range(max_new_tokens):
            logits = self.next_logits(idx[-self.block_size:]) / max(temperature, 1e-6)
            probs = _softmax(logits)
            nxt = int(rng.choice(len(probs), p=probs))
            idx.append(nxt)
            yield self.chars[nxt]

    def generate(self, prompt, max_new_tokens=300, temperature=0.8, seed=None):
        return prompt + "".join(self.stream(prompt, max_new_tokens, temperature, seed))
