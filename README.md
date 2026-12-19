# microGPT

A GPT-style, character-level language model built **from scratch in PyTorch**: causal multi-head self-attention, transformer blocks, training loop and text generation. Trained on Tiny Shakespeare.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kavyajain31/microGPT/blob/main/notebooks/01_build_gpt.ipynb)

## Results

| Model | Parameters | Val loss |
|---|---|---|
| Bigram baseline (one character of context) | 0.004M | 2.4847 |
| **microGPT** (4 layers, 4 heads, 128-dim, context 128) | 0.82M | **1.5568** |

That is a **37% reduction** in validation loss over the baseline. Training takes about 3.5 minutes on a free Colab T4 GPU.

![Loss curve](results/loss_curve.png)

### Sample output (prompt: `ROMEO:`, temperature 0.8)

```
ROMEO:
Why, he did our head with him;
There you see his happy set before it will.

GRUMIO:
O, sir, think and That that should hither content Edward's a
mother manstress of his false, sir nor the sky an heir
With liberches his pleasure soul. Sir the Duke:
```

The model learned the structure of a play (speaker names, line breaks, mostly real words). The sentences don't make sense, which is expected for a model this small.

## Architecture

- Token embeddings plus learned position embeddings
- 4 transformer blocks, each with:
  - causal multi-head self-attention (4 heads, scaled dot-product, lower-triangular mask)
  - a feed-forward layer (128 → 512 → 128, ReLU)
  - pre-LayerNorm and residual connections
  - dropout of 0.2
- Final LayerNorm and a linear layer producing next-character logits
- Trained with AdamW (lr 1e-3), batch size 64, 5000 steps, 90/10 train/validation split

## Project structure

```
microGPT/
├── model.py        # architecture
├── train.py        # training script (all hyperparameters are flags)
├── generate.py     # text generation from a checkpoint
├── notebooks/
│   └── 01_build_gpt.ipynb   # step-by-step build: tokenizer, bigram baseline, attention, GPT
├── checkpoints/    # trained weights
├── results/        # loss history, plots, sample outputs
└── requirements.txt
```

## Run it

```bash
git clone https://github.com/kavyajain31/microGPT.git
cd microGPT
pip install -r requirements.txt

# train (downloads Tiny Shakespeare automatically)
python train.py --run_name model

# try a bigger model
python train.py --n_layer 6 --n_head 6 --n_embd 192 --run_name bigger

# generate text
python generate.py --prompt "ROMEO:" --tokens 400 --temperature 0.8
```

## What I learned

- Why attention needs a causal mask, and how masking with `-inf` before softmax gives zero weight to future tokens
- Why attention scores are scaled by 1/√head_size (keeps softmax from saturating)
- How residual connections and LayerNorm keep deeper networks trainable
- How to read train and validation loss to spot overfitting

## Credits

Built following Andrej Karpathy's "Let's build GPT: from scratch, in code, spelled out" lecture, then reorganised into scripts, with my own training runs and experiments.

## License

MIT
