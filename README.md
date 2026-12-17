# LLM-Lab

A from-scratch PyTorch implementation of the Qwen3 forward pass. The default configuration matches Qwen3-0.6B-Base.

## Qwen3-0.6B

`Qwen3Model` stacks 28 decoder layers with a hidden size of 1024. Each layer uses grouped-query attention followed by a SwiGLU feed-forward network. Each pair of query heads shares one of 8 key-value heads. Each head has 128 channels.

`Qwen3ForCausalLM` projects the final hidden states to vocabulary logits. Its `lm_head.weight` shares the same parameter as `model.embed_tokens.weight`.

![Qwen3-0.6B architecture](docs/images/qwen3-0-6b.webp)

## Project Structure

```text
models/qwen3/
├── __init__.py  # Model and configuration exports
├── config.py    # Model dimensions and parameters
├── layers.py    # RMSNorm, SwiGLU, RoPE, and grouped-query attention
└── model.py     # Transformer decoder and language model
docs/images/     # Architecture diagram
pretraining/     # Configuration, token streams, training steps, and checkpoints
```

## Quick Start

Install PyTorch with `python -m pip install torch`. Run this small, randomly initialized model from the project root on CPU.

```python
import torch

from models.qwen3 import Qwen3Config, Qwen3ForCausalLM

config = Qwen3Config(
    vocab_size=1024,
    hidden_size=64,
    intermediate_size=192,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
    max_position_embeddings=1024,
)
model = Qwen3ForCausalLM(config).eval()
input_ids = torch.randint(0, config.vocab_size, (1, 16))
with torch.no_grad():
    logits = model(input_ids)
print(logits.shape)  # torch.Size([1, 16, 1024])
```

`input_ids` has shape `[B, T]`, where `B` is the batch size and `T` is the sequence length. The output has shape `[B, T, vocab_size]`. `logits[:, -1, :]` contains the next-token scores for each sequence.

## Load Qwen3-0.6B-Base

Install `safetensors` with `python -m pip install safetensors` and place the official `model.safetensors` file in `weights/Qwen3-0.6B-Base/`. The checkpoint stores the shared embedding once. `load_model` handles the tied output weight during strict loading.

```python
from omegaconf import OmegaConf
from safetensors.torch import load_model

from models.qwen3 import Qwen3Config, Qwen3ForCausalLM

config = Qwen3Config(**OmegaConf.load("models/qwen3/configs/0.6b.yaml"))
model = Qwen3ForCausalLM(config).bfloat16().eval()
load_model(model, "weights/Qwen3-0.6B-Base/model.safetensors", strict=True)
```

## Numerical Precision

The forward pass follows the eager implementation in Hugging Face Transformers.

- RMSNorm normalizes in FP32, casts the result back to the input dtype, then multiplies by the learned weight.
- RoPE computes the sine and cosine tables in FP32 and casts them to the input dtype before rotating queries and keys.
- Attention scales the scores by `head_dim ** -0.5` and computes softmax in FP32 before casting the probabilities back to the query dtype.

## Small Qwen3 Pre-training

The training scripts initialize a Qwen3 model with 8 layers, hidden size 384, intermediate size 1152, and a context length of 1024. Attention uses 6 query heads and 3 key-value heads with head dimension 64. The input embedding and output projection share the 16,384-token vocabulary.

Set the architecture in [small.yaml](models/qwen3/configs/small.yaml) and training parameters in [the experiment config](pretraining/configs/small.yaml). Data preparation runs on CPU. Training uses one BF16-capable GPU. The default is `cuda:1`. Pass `--device cuda:0` to use the first GPU.

From the project root, run

```bash
uv sync
uv run python -m pretraining.prepare_data
uv run python -m pretraining.train
```

`prepare_data` reads local shards under `data/cosmopedia-v2/` and uses `tokenizers/small-lm-16k/own-16384/tokenizer.json`. A deterministic hash assigns each document to a split. The script appends `<|endoftext|>` to each document and writes little-endian uint16 token IDs and `metadata.json` to `data/cosmopedia-16k/`. The split targets are 400M train and 2M validation tokens. The last complete document can take a split over its target. If the available shards fall short, preparation saves the available data when both splits contain documents.

`train` makes one sequential pass over up to 400M training tokens, or the available token count when it is smaller. It uses AdamW with a peak learning rate of `3e-4`, linear warmup, cosine decay to 10% of the peak, and BF16 autocast with FP32 parameters. The defaults of `training.batch_size = 4` and `training.grad_accum = 16` give 65,536 tokens per full optimizer step.

Each run saves its configuration and per-step metrics in `runs/qwen3-16k/`. Training refreshes the PNG charts in `figures/` every 100 steps and at completion. Validation and checkpointing run every 250 steps and at completion.

Use `uv run python -m pretraining.train --resume` to continue from `latest.pt` with the same dataset and training plan. Set `hardware.peak_tflops` to the GPU's dense BF16 throughput for the MFU estimate.
