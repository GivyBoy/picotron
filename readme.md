# Pretraining Research Env

This repo is a playground for experimenting with pretraining language models

The goal: create a small but flexible codebase where you can:

- Spin up dense Transformer architectures (GPT-style) from configs
- Plug in new data sources with minimal glue code
- Run experiments with logging + eval benchmarks wired in

It's meant for learning and research (as of now), not for squeezing the last 0.1% out of a production-scale training run

**Note:** a more detailed readme will be uploaded soon, where I will walk through pretty much all aspects of the repo

---

## Features

- **Configurable Transformers**  
  You can define a `transformer_config` that matches pretty much any dense Transformer released to date (GPT-style, LLaMA-ish, etc.). Change depths, widths, heads, RoPE vs sinusoidal (or NoPE), FFN types, etc.

- **Source-agnostic data pipeline**  
  The data stack is built on iterable datasets and simple extractors:

  - Drop in new raw datasets (e.g. new Hugging Face datasets, your own text dumps)
  - Define how to extract text fields
  - Optionally write a custom collate function (the fixed-length LM collate works out of the box for many setups)

- **Streaming pretraining on FineWeb**  
  Out of the box, it can stream from [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) using Hugging Face `datasets` and pretrain a GPT-like model

- **Logging & experiment tracking (optional W&B)**

  - Weights & Biases integration for experiment tracking, gradients, and metrics
  - Can be disabled with a flag if you don't want external logging

- **Built-in evaluation benchmarks**
  - [HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag) multiple-choice accuracy.
  - [GPQA](https://huggingface.co/datasets/casimiir/gpqa) multiple-choice accuracy.
    These can be run periodically during training to "quiz" the model.

---

## What you can do with it

### 1. Define a model

Create a `transformer_config` that matches your desired architecture:

```python
from model import transformer_config, transformer

cfg = transformer_config(
    model_name="my-gpt",
    vocab_size=vocab_size,
    d_model=2048,
    n_layers=24,
    n_heads=16,
    n_kv_heads=4,
    expansion_factor=4,
    max_seq_len=2048,
    norm_type="rms_norm",
    ffn_type="swiglu",
    pos_encoding="rope",
    qk_norm_type="rms_norm",
    attn_impl="sdpa",
    attn_dropout=0.0,
    tie_emb=True,
)

model = transformer(cfg, use_rope=True)
```

If you want to mimic a known architecture, you can either:

- Use a helper like `transformer_config.llama2_7b(...)`, or
- Create your own `@classmethod` preset

### 2. Plug in a new data source

To use a new dataset:

1. Initialize (or train) your tokenizer of choice.
2. Write a new raw dataset wrapper (e.g. over HF `datasets` streaming, webtext dumps, JSONL, etc.)
3. Implement a `DataExtractor`-like class to:

   - Pick the text field(s).
   - Optionally apply templates / formatting.

4. Optionally write a new collate function (the fixed-length LM collate is often fine)

The core design is: **raw dataset -> token IDs -> chunked sequences -> collate to batches**

### 3. Train

Once the model config, dataset, and training config are defined, call the training loop
With the `train.py` entrypoint (example):

```bash
python train.py \
  --d_model 128 \
  --n_layers 32 \
  --n_heads 8 \
  --n_kv_heads 4 \
  --max_seq_len 64 \
  --batch_size 1 \
  --max_steps 5000 \
  --lr 3e-4 \
  --grad_accum_steps 4
```

To disable W&B logging entirely:

```bash
python train.py ... --no_wandb
```

---

## Roadmap / TODO

Planned extensions (in no particular order):

1. **MoE functionality**

   - Gated / top-k experts
   - Routing + load balancing losses

2. **More optimizers and schedulers**

   - Muon, Lion, AdamW variants, Shampoo, etc
   - More scheduling options beyond cosine/linear

3. **Post-training stack**

   - (a) SFT (supervised finetuning)
   - (b) Instruction tuning
   - (c) RL (e.g. PPO-style training)
   - (d) RL-zero style setups for self-play / self-improvement
   - (e) MFU optimizations (via kernels)

4. **Linear and Hybrid Attention Variants**

5. **Resume-from-checkpoint training**

6. **More sampling methods**

---

I am not trying to be a full-fledged framework like Megatron, but a _research lab bench_ where you can rapidly prototype new architectures, losses, and training tricks for language model pretraining.
