"""Cached conditioning for probabilistic SOH forecasts."""
from __future__ import annotations

import torch
from torch import Tensor
import torch.nn as nn
from anchortrendflow.models.dit import DiT

def encode_condition(model: DiT, condition: Tensor, neighbors: Tensor | None = None) -> Tensor | dict[str, Tensor]:
    """Encode capacity matrices once, without conditioning dropout."""
    if condition.ndim == 3:
        condition = condition.unsqueeze(1)
    global_condition = model.y_embedder(condition, train=False)
    if model.horizon_conditioner is None and model.reference_attention is None:
        return global_condition
    context = {"global": global_condition}
    if model.horizon_conditioner is not None:
        context["future_tokens"] = model.horizon_conditioner(condition)
    if model.reference_attention is not None:
        if neighbors is None:
            raise ValueError("Missing lead-specific memory")
        context["drift"] = model.reference_attention(global_condition, neighbors)
    return context


def forward_with_encoded_condition(
    model: DiT,
    x: torch.Tensor,
    timestep: torch.Tensor,
    condition_embedding: torch.Tensor | dict[str, torch.Tensor],
) -> torch.Tensor:
    """Evaluate DiT with cached (B, D) capacity embeddings instead of raw matrices."""
    if timestep.ndim == 0:
        timestep = timestep.expand(x.shape[0])
    elif timestep.shape[0] == 1:
        timestep = timestep.expand(x.shape[0])
    if isinstance(condition_embedding, dict):
        return model.field(x, timestep, condition_embedding["global"],
                           condition_embedding.get("future_tokens"), condition_embedding.get("drift"))
    return model.field(x, timestep, condition_embedding)


class CachedConditionFlowModel(nn.Module):
    """Reuse condition embeddings across ODE evaluations and count vector-field calls."""
    def __init__(self, model: DiT) -> None:
        """Wrap a DiT and initialize its ODE function-evaluation counter."""
        super().__init__()
        self.model = model
        self.function_evaluations = 0

    def forward(self, x: Tensor, t: Tensor,
                model_extras: Tensor | None = None) -> Tensor:
        """Evaluate one ODE state using the condition embedding in model_extras."""
        self.function_evaluations += 1
        return forward_with_encoded_condition(
            self.model, x, t, model_extras
        )


