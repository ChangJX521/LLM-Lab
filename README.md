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
from safetensors.torch import load_model

from models.qwen3 import Qwen3Config, Qwen3ForCausalLM

model = Qwen3ForCausalLM(Qwen3Config()).bfloat16().eval()
load_model(model, "weights/Qwen3-0.6B-Base/model.safetensors", strict=True)
```

## Numerical Precision

The forward pass follows the eager implementation in Hugging Face Transformers.

- RMSNorm normalizes in FP32, casts the result back to the input dtype, then multiplies by the learned weight.
- RoPE computes the sine and cosine tables in FP32 and casts them to the input dtype before rotating queries and keys.
- Attention scales the scores by `head_dim ** -0.5` and computes softmax in FP32 before casting the probabilities back to the query dtype.
