"""B: batch, T: sequence, H: query heads, K: KV heads, D: head dimension.
C: hidden size, I: intermediate size.
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import Qwen3Config


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        values = x.float()
        rms = torch.sqrt(values.square().mean(dim=-1, keepdim=True) + self.eps)
        return (self.gamma * (values / rms)).to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.W_gate = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.W_up = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.W_down = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        hidden = F.silu(self.W_gate(x)) * self.W_up(x)  # [B, T, I]
        return self.W_down(hidden)  # [B, T, C]


def compute_rope(
    head_dim: int,
    seq_len: int,
    rope_theta: float = 1e6,
    *,
    device: torch.device | None = None,
) -> tuple[Tensor, Tensor]:
    indices = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
    inv_freq = rope_theta ** (-indices / head_dim)
    positions = torch.arange(seq_len, dtype=torch.float32, device=device)
    angles = torch.outer(positions, inv_freq)  # [T, D // 2]
    return angles.cos(), angles.sin()


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate paired channels from opposite halves of each head."""
    left, right = x.chunk(2, dim=-1)  # [B, H or K, T, D // 2]
    rotated = torch.cat((left * cos - right * sin, left * sin + right * cos), dim=-1)
    return rotated.to(x.dtype)


class GroupedQueryAttention(nn.Module):
    def __init__(self, config: Qwen3Config) -> None:
        super().__init__()
        self.head_dim = config.head_dim
        self.heads_per_kv = config.num_attention_heads // config.num_key_value_heads
        query_dim = config.num_attention_heads * self.head_dim
        kv_dim = config.num_key_value_heads * self.head_dim
        bias = config.attention_bias

        self.W_q = nn.Linear(config.hidden_size, query_dim, bias=bias)
        self.W_k = nn.Linear(config.hidden_size, kv_dim, bias=bias)
        self.W_v = nn.Linear(config.hidden_size, kv_dim, bias=bias)
        self.W_o = nn.Linear(query_dim, config.hidden_size, bias=bias)
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.dropout = nn.Dropout(config.attention_dropout)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        head_shape = (-1, self.head_dim)
        q = self.W_q(x).unflatten(-1, head_shape).transpose(1, 2)  # [B, H, T, D]
        k = self.W_k(x).unflatten(-1, head_shape).transpose(1, 2)  # [B, K, T, D]
        v = self.W_v(x).unflatten(-1, head_shape).transpose(1, 2)  # [B, K, T, D]

        q = apply_rope(self.q_norm(q), cos, sin)
        k = apply_rope(self.k_norm(k), cos, sin)
        k = k.repeat_interleave(self.heads_per_kv, dim=1)  # [B, H, T, D]
        v = v.repeat_interleave(self.heads_per_kv, dim=1)  # [B, H, T, D]

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B, H, T, T]
        seq_len = x.size(1)
        causal_mask = torch.ones(
            seq_len, seq_len, dtype=torch.bool, device=x.device
        ).triu(1)
        scores = scores.masked_fill(causal_mask, float("-inf"))
        weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(v.dtype)
        context = self.dropout(weights) @ v  # [B, H, T, D]
        context = context.transpose(1, 2).flatten(2)  # [B, T, H * D]
        return self.W_o(context)  # [B, T, C]
