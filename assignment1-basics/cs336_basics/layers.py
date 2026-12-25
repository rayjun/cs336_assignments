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
