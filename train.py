"""Train the GPT model on a text file.

Example:
    python train.py                       # tiny Shakespeare, default settings
    python train.py --n_layer 6 --n_head 6 --n_embd 192 --run_name bigger
"""
import argparse
import json
import os
import time
import urllib.request
from dataclasses import asdict

import torch

from model import GPTConfig, GPTLanguageModel

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/input.txt")
    p.add_argument("--run_name", default="model")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--block_size", type=int, default=128)
    p.add_argument("--n_embd", type=int, default=128)
    p.add_argument("--n_head", type=int, default=4)
    p.add_argument("--n_layer", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--max_iters", type=int, default=5000)
    p.add_argument("--eval_interval", type=int, default=500)
    p.add_argument("--eval_iters", type=int, default=100)
    p.add_argument("--seed", type=int, default=1337)
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)

    # ---- data ----
    if not os.path.exists(args.data):
        os.makedirs(os.path.dirname(args.data) or ".", exist_ok=True)
        print("Downloading tiny Shakespeare...")
        urllib.request.urlretrieve(DATA_URL, args.data)
    with open(args.data, "r", encoding="utf-8") as f:
        text = f.read()

    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    def get_batch(split):
        d = train_data if split == "train" else val_data
        ix = torch.randint(len(d) - args.block_size, (args.batch_size,))
        x = torch.stack([d[i:i + args.block_size] for i in ix])
        y = torch.stack([d[i + 1:i + args.block_size + 1] for i in ix])
        return x.to(device), y.to(device)

    # ---- model ----
    cfg = GPTConfig(
        vocab_size=len(chars),
        block_size=args.block_size,
        n_embd=args.n_embd,
        n_head=args.n_head,
        n_layer=args.n_layer,
        dropout=args.dropout,
    )
    model = GPTLanguageModel(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device: {device} | vocab: {len(chars)} | parameters: {n_params / 1e6:.2f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    @torch.no_grad()
    def estimate_loss():
        model.eval()
        out = {}
        for split in ("train", "val"):
            losses = torch.zeros(args.eval_iters)
            for k in range(args.eval_iters):
                X, Y = get_batch(split)
                _, loss = model(X, Y)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    # ---- training loop ----
    history = []
    start = time.time()
    for step in range(args.max_iters + 1):
        if step % args.eval_interval == 0:
            l = estimate_loss()
            history.append({"step": step, "train": l["train"], "val": l["val"]})
            print(f"step {step}: train {l['train']:.4f} | val {l['val']:.4f} ({time.time() - start:.0f}s)")
        if step == args.max_iters:
            break
        xb, yb = get_batch("train")
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    # ---- save checkpoint (weights + config + vocabulary) and loss history ----
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    ckpt_path = f"checkpoints/{args.run_name}.pt"
    torch.save({"model": model.state_dict(), "config": asdict(cfg), "chars": chars}, ckpt_path)
    with open(f"results/{args.run_name}_history.json", "w") as f:
        json.dump({"args": vars(args), "parameters": n_params, "history": history}, f, indent=2)
    print(f"saved {ckpt_path} | final val loss {history[-1]['val']:.4f}")


if __name__ == "__main__":
    main()
