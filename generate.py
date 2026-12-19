"""Generate text from a trained checkpoint.

Example:
    python generate.py --prompt "ROMEO:" --tokens 400 --temperature 0.8
"""
import argparse

import torch

from model import GPTConfig, GPTLanguageModel


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/model.pt")
    p.add_argument("--prompt", default="")
    p.add_argument("--tokens", type=int, default=500)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.seed is not None:
        torch.manual_seed(args.seed)

    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = GPTConfig(**ckpt["config"])
    chars = ckpt["chars"]
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    model = GPTLanguageModel(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # characters the model has never seen are skipped
    ids = [stoi[c] for c in args.prompt if c in stoi]
    if not ids:
        ids = [0]
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    out = model.generate(idx, args.tokens, temperature=args.temperature)[0].tolist()
    print("".join(itos[i] for i in out))


if __name__ == "__main__":
    main()
