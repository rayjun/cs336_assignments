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
