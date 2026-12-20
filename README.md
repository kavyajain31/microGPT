# microGPT

**[Try the live demo](https://microgpt31.streamlit.app/)** · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kavyajain31/microGPT/blob/main/notebooks/01_build_gpt.ipynb)

A GPT-style, character-level language model built **from scratch in PyTorch**: causal multi-head self-attention, transformer blocks, a training pipeline, ablation experiments, and a live chat demo. Trained on Tiny Shakespeare.

## Results

| Model | Parameters | Val loss |
|---|---|---|
| Bigram baseline (one character of context) | 0.004M | 2.4847 |
| microGPT baseline (4 layers, 4 heads, 128-dim) | 0.82M | 1.5568 |
| **microGPT wide** (4 layers, 8 heads, 256-dim) | 3.22M | **1.4967** |

The best model cuts validation loss by **40%** against the bigram baseline. The baseline model trains in about 3.5 minutes on a free Colab T4 GPU; the wide one takes about 9 minutes.

![Training curve](results/loss_curve.png)

### Sample output (wide model, prompt `ROMEO:`, temperature 0.8)

```
ROMEO:
But, then once do not the next of my helm.

BUCKINGHAM:
Not be in the next sepulchre of the Warwick,
Nor we will all the run thus reason the greater:
For he's the confusion and the daughter,
Whose unresting enemies of thy wars,
Which hands by any patience crave leaden of thee.
```

The model learned the structure of a play (speaker names, verse-like lines, mostly real words). The sentences don't make sense, which is expected for a 3M-parameter model trained on 1 MB of text.

## Experiments

I changed one setting at a time from the baseline (4 layers, 4 heads, 128-dim, dropout 0.2) and trained each for 5000 steps. One run per setting.

| Run | Layers | Heads | Embd | Dropout | Params | Train loss | Val loss | Gap |
|---|---|---|---|---|---|---|---|---|
| **wide** | 4 | 8 | 256 | 0.2 | 3.22M | 1.1849 | **1.4967** | 0.31 |
| layers6 | 6 | 4 | 128 | 0.2 | 1.22M | 1.2974 | 1.5247 | 0.23 |
| baseline | 4 | 4 | 128 | 0.2 | 0.82M | 1.3484 | 1.5568 | 0.21 |
| nodropout | 4 | 4 | 128 | 0.0 | 0.82M | 1.2169 | 1.5595 | 0.34 |
| layers2 | 2 | 4 | 128 | 0.2 | 0.43M | 1.4541 | 1.6676 | 0.21 |

![Experiments](results/experiments.png)

**Findings**
- More capacity lowers validation loss. The 2-layer model is clearly worst, and the wider model is best.
- Larger models overfit more: the train/validation gap grows from 0.21 to 0.31, since the dataset is only about 1 MB.
- Removing dropout lowered train loss but widened the gap and left validation loss unchanged, so at this scale dropout reduced overfitting without improving validation loss.
- With a single seed per setting, differences under about 0.02 (for example wide vs. 6 layers) are within what I'd expect from noise.

## Live demo

The demo is a chat with a Shakespeare character (Romeo, Juliet, Gloucester and others). Your message and the conversation so far are written as a play script, and the model continues it as that character, streaming the reply as it goes.

It is **not** an assistant. The model only predicts the next character of Shakespeare-style text, so it can't answer questions or follow instructions, and it sees only the last 128 characters of the conversation.

To keep deployment light and free, the demo does not use PyTorch. `export_npz.py` converts the trained weights to a NumPy file and `demo/numpy_gpt.py` re-implements the forward pass in NumPy (attention, LayerNorm, feed-forward and sampling). The app is built with Streamlit and hosted on Streamlit Community Cloud.

## Architecture

- Token embeddings plus learned position embeddings (context length 128)
- Transformer blocks, each with:
  - causal multi-head self-attention (scaled dot-product, lower-triangular mask)
  - a feed-forward layer (n_embd → 4×n_embd → n_embd, ReLU)
  - pre-LayerNorm and residual connections
  - dropout of 0.2
- Final LayerNorm and a linear layer producing next-character logits
- AdamW (lr 1e-3), batch size 64, 5000 steps, 90/10 train/validation split

## Project structure

```
microGPT/
├── model.py          # architecture (PyTorch)
├── train.py          # training script, all hyperparameters are flags
├── generate.py       # text generation from a checkpoint
├── export_npz.py     # converts a checkpoint to NumPy weights for the demo
├── demo/
│   ├── streamlit_app.py   # chat interface
│   ├── numpy_gpt.py       # NumPy-only inference
│   ├── wide.npz           # exported weights
│   └── requirements.txt
├── notebooks/
│   ├── 01_build_gpt.ipynb       # step-by-step build: tokenizer, bigram baseline, attention, GPT
│   └── 02_experiments.ipynb     # ablation runs, results table and chart
├── checkpoints/      # trained weights (model.pt, wide.pt)
├── results/          # loss histories, plots, sample outputs
└── requirements.txt
```

## Run it

```bash
git clone https://github.com/kavyajain31/microGPT.git
cd microGPT
pip install -r requirements.txt

# train (downloads Tiny Shakespeare automatically)
python train.py --run_name model

# train the wide model
python train.py --n_embd 256 --n_head 8 --run_name wide

# generate text
python generate.py --checkpoint checkpoints/wide.pt --prompt "ROMEO:" --tokens 400 --temperature 0.8

# run the chat demo locally
pip install -r demo/requirements.txt
streamlit run demo/streamlit_app.py
```

To rebuild the demo weights after retraining: `python export_npz.py checkpoints/wide.pt demo/wide.npz`.

## What I learned

- Why attention needs a causal mask, and how masking with `-inf` before softmax gives future positions zero weight
- Why attention scores are scaled by 1/√head_size (it keeps softmax from saturating)
- How residual connections and LayerNorm keep deeper networks trainable
- How to read train and validation loss to spot overfitting, and why more capacity needs more data
- How to run controlled experiments and avoid over-reading differences that are within noise
- How to deploy a model cheaply by re-implementing inference without the training framework

## Limitations

- Character-level model: no word-level understanding, and it invents words
- Trained on 1 MB of text, so larger models overfit
- Single run per experiment, no confidence intervals
- Context window of 128 characters

## Credits

Built following Andrej Karpathy's "Let's build GPT: from scratch, in code, spelled out" lecture, then extended with a scripted training pipeline, my own experiments, and the NumPy-based chat demo.

## License

MIT
MIT
