from dataclasses import dataclass


@dataclass
class Qwen3Config:
    """Default dimensions for Qwen3-0.6B."""

    vocab_size: int = 151936
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_hidden_layers: int = 28

    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128

    max_position_embeddings: int = 32768
    rope_theta: float = 1e6
    rms_norm_eps: float = 1e-6

    attention_bias: bool = False
    attention_dropout: float = 0.0
    tie_word_embeddings: bool = True
    initializer_range: float = 0.02

    def __post_init__(self) -> None:
        if self.num_attention_heads <= 0 or self.num_key_value_heads <= 0:
            raise ValueError("Attention head counts must be positive")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads"
            )
        if self.head_dim <= 0 or self.head_dim % 2:
            raise ValueError("RoPE requires a positive, even head_dim")
        if self.rope_theta <= 0 or self.rms_norm_eps <= 0:
            raise ValueError("rope_theta and rms_norm_eps must be positive")
