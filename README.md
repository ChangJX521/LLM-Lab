# LLM-Lab

A from-scratch implementation of large language models in PyTorch. The project currently includes the Qwen3-0.6B architecture and forward pass.

## Qwen3-0.6B

The model has 28 decoder layers and a hidden size of 1024. Each layer applies RMSNorm to queries and keys before rotary positional embeddings (RoPE). Its 16 query heads share 8 key-value heads, with a head dimension of 128. Attention output passes through a residual connection and a SwiGLU feed-forward network. A final RMSNorm and vocabulary projection produce the logits. The input embedding and vocabulary projection share weights.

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

## Usage

Install PyTorch in a Python 3.10+ environment with `python -m pip install torch`. Run the following example from the project root. It uses a randomly initialized small model and can run on a CPU. Use `Qwen3Config()` to select the default 0.6B configuration.

```python
import torch

from models.qwen3 import Qwen3, Qwen3Config

config = Qwen3Config(
    vocab_size=1024,
    hidden_size=64,
    intermediate_size=192,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
)
model = Qwen3(config).eval()
input_ids = torch.randint(0, config.vocab_size, (1, 16))
with torch.no_grad():
    logits = model(input_ids)
print(logits.shape)  # torch.Size([1, 16, 1024])
```

The input `input_ids` has shape `[B, T]`, where `B` is the batch size and `T` is the sequence length. The output has shape `[B, T, vocab_size]`. `logits[:, -1, :]` contains the vocabulary scores for the next token in each sequence.
