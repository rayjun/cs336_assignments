import math

import torch
from torch import nn

class Linear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        tensor = torch.empty((out_features, in_features), device=device, dtype=dtype)
        std = math.sqrt(2 / (in_features + out_features))
        self.weights = nn.Parameter(tensor)

        nn.init.trunc_normal_(
            self.weights,
            mean=0.0,
            std= std,
            a= -3 * std,
            b= 3 * std,
        )

    def forward(
        self,
        x: torch.Tensor
    ) -> torch.Tensor:
        return x @ self.weights.t()

class Embedding(nn.Module):

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        device=None,
        dtype=None,
    ):
        super().__init__()

        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        tensor = torch.empty(
            (num_embeddings, embedding_dim),
            device=device,
            dtype=dtype,
        )

        self.weights = nn.Parameter(tensor)
        nn.init.trunc_normal_(
            self.weights,
            mean=0.0,
            std=1.0,
            a=-3.0,
            b=3.0,
          )

    def forward(
        self,
        token_ids: torch.Tensor,
    ) -> torch.Tensor:
        return self.weights[token_ids]


class RMSNorm(nn.Module):
    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)
        mean_square = x.pow(2).mean(dim=-1, keepdim=True)
        normalized = x * torch.rsqrt(mean_square + self.eps)
        result = normalized * self.weight
        return result.to(in_dtype)


def silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


class SwiGLU(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int | None = None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.d_model = d_model

        if d_ff is None:
            d_ff = math.ceil((8 / 3 * d_model) / 64) * 64

        self.d_ff = d_ff
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = silu(self.w1(x))
        up = self.w3(x)
        hidden = gate * up
        return self.w2(hidden)


class RotaryPositionalEmbedding(nn.Module):
    sin_cached: torch.Tensor
    cos_cached: torch.Tensor

    def __init__(
        self,
        theta: float,
        d_k: int,
        max_seq_len: int,
        device=None,
    ):
        super().__init__()
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len

        indices = torch.arange(0, d_k, 2, device=device, dtype=torch.float32)
        inv_freq = theta ** (-indices / d_k)
        positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
        angles = positions[:, None] * inv_freq[None, :]

        self.register_buffer("sin_cached", torch.sin(angles), persistent=False)
        self.register_buffer("cos_cached", torch.cos(angles), persistent=False)

    def forward(self, x: torch.Tensor, token_position: torch.Tensor) -> torch.Tensor:
        sin = self.sin_cached[token_position]
        cos = self.cos_cached[token_position]

        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        rotated_x_even = x_even * cos - x_odd * sin
        rotated_x_odd = x_even * sin + x_odd * cos

        result = torch.stack((rotated_x_even, rotated_x_odd), dim=-1).flatten(-2)
        return result.to(x.dtype)


def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    max_x = x.max(dim=dim, keepdim=True)[0]
    exp_x = torch.exp(x - max_x)
    sum_exp_x = exp_x.sum(dim=dim, keepdim=True)
    return exp_x / sum_exp_x


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])

    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
        # Avoid softmax on an all-masked row; zero its weights below.
        scores = scores.masked_fill(~mask.any(dim=-1, keepdim=True), 0.0)

    attention_weights = softmax(scores, dim=-1)
    if mask is not None:
        attention_weights = attention_weights.masked_fill(~mask, 0.0)

    return attention_weights @ v


class CausalMultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        rope: RotaryPositionalEmbedding | None = None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        if num_heads <= 0 or d_model % num_heads != 0:
            raise ValueError("num_heads must be positive and divide d_model evenly")

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.rope = rope

        self.q_linear = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_linear = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_linear = Linear(d_model, d_model, device=device, dtype=dtype)
        self.out_linear = Linear(d_model, d_model, device=device, dtype=dtype)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.unflatten(-1, (self.num_heads, self.d_head)).transpose(-3, -2)

    def forward(self, x: torch.Tensor, token_position: torch.Tensor | None = None) -> torch.Tensor:
        q = self._split_heads(self.q_linear(x))
        k = self._split_heads(self.k_linear(x))
        v = self._split_heads(self.v_linear(x))

        seq_len = x.shape[-2]
        if self.rope is not None:
            if token_position is None:
                token_position = torch.arange(seq_len, device=x.device)
            # All heads share the positions for a given batch item.
            token_position = token_position.unsqueeze(-2)
            q = self.rope(q, token_position)
            k = self.rope(k, token_position)

        mask = torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device).tril()
        output = scaled_dot_product_attention(q, k, v, mask)
        output = output.transpose(-3, -2).flatten(-2)
        return self.out_linear(output)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int | None = None,
        rope: RotaryPositionalEmbedding | None = None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.attention = CausalMultiHeadSelfAttention(d_model, num_heads, rope=rope, device=device, dtype=dtype)
        self.ffn = SwiGLU(d_model, d_ff=d_ff, device=device, dtype=dtype)
        self.norm1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.norm2 = RMSNorm(d_model, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, token_position: torch.Tensor | None = None) -> torch.Tensor:
        residual = x
        x = self.norm1(x)
        x = self.attention(x, token_position=token_position)
        x = x + residual

        residual = x
        x = self.norm2(x)
        x = self.ffn(x)
        return x + residual
