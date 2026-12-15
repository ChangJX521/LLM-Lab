"""B: batch, T: sequence, H: query heads, K: KV heads, D: head dimension.
C: hidden size, I: intermediate size.
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import Qwen3Config


class Qwen3RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        values = x.float()
        variance = values.square().mean(dim=-1, keepdim=True)
        normalized = values * torch.rsqrt(variance + self.eps)
        return self.weight * normalized.to(x.dtype)


class Qwen3MLP(nn.Module):
    def __init__(self, config: Qwen3Config) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: Tensor) -> Tensor:
        hidden = self.act_fn(self.gate_proj(x)) * self.up_proj(x)  # [B, T, I]
        return self.down_proj(hidden)  # [B, T, C]


class Qwen3RotaryEmbedding(nn.Module):
    def __init__(self, config: Qwen3Config) -> None:
        super().__init__()
        self.head_dim = config.head_dim
        self.rope_theta = config.rope_theta

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        indices = torch.arange(
            0, self.head_dim, 2, dtype=torch.float32, device=x.device
        )
        inv_freq = 1.0 / (self.rope_theta ** (indices / self.head_dim))
        positions = torch.arange(x.size(1), dtype=torch.float32, device=x.device)
        angles = torch.outer(positions, inv_freq)  # [T, D // 2]
        return angles.cos().to(x.dtype), angles.sin().to(x.dtype)


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate paired channels from opposite halves of each head."""
    left, right = x.chunk(2, dim=-1)  # [B, H or K, T, D // 2]
    return torch.cat((left * cos - right * sin, left * sin + right * cos), dim=-1)


class Qwen3Attention(nn.Module):
    def __init__(self, config: Qwen3Config) -> None:
        super().__init__()
        self.head_dim = config.head_dim
        self.scaling = self.head_dim**-0.5
        self.num_key_value_groups = (
            config.num_attention_heads // config.num_key_value_heads
        )
        query_dim = config.num_attention_heads * self.head_dim
        kv_dim = config.num_key_value_heads * self.head_dim
        bias = config.attention_bias

        self.q_proj = nn.Linear(config.hidden_size, query_dim, bias=bias)
        self.k_proj = nn.Linear(config.hidden_size, kv_dim, bias=bias)
        self.v_proj = nn.Linear(config.hidden_size, kv_dim, bias=bias)
        self.o_proj = nn.Linear(query_dim, config.hidden_size, bias=bias)
        self.q_norm = Qwen3RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, config.rms_norm_eps)
        self.attention_dropout = config.attention_dropout

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        head_shape = (-1, self.head_dim)
        q = self.q_proj(x).unflatten(-1, head_shape).transpose(1, 2)  # [B, H, T, D]
        k = self.k_proj(x).unflatten(-1, head_shape).transpose(1, 2)  # [B, K, T, D]
        v = self.v_proj(x).unflatten(-1, head_shape).transpose(1, 2)  # [B, K, T, D]

        q = apply_rope(self.q_norm(q), cos, sin)
        k = apply_rope(self.k_norm(k), cos, sin)
        k = k.repeat_interleave(self.num_key_value_groups, dim=1)  # [B, H, T, D]
        v = v.repeat_interleave(self.num_key_value_groups, dim=1)  # [B, H, T, D]

        scores = (q @ k.transpose(-2, -1)) * self.scaling  # [B, H, T, T]
        seq_len = x.size(1)
        causal_mask = torch.ones(
            seq_len, seq_len, dtype=torch.bool, device=x.device
        ).triu(1)
        scores = scores.masked_fill(causal_mask, float("-inf"))
        weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        weights = F.dropout(weights, p=self.attention_dropout, training=self.training)
        context = weights @ v  # [B, H, T, D]
        context = context.transpose(1, 2).flatten(2)  # [B, T, H * D]
        return self.o_proj(context)  # [B, T, C]
