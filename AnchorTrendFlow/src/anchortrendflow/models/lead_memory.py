"""Lead-masked, multi-scale reference attention for the AnchorTrendFlow field."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def keys(x: Tensor, scales: tuple[int, ...]) -> list[Tensor]:
    """One normalized shape key per scale. Padding never uses a cycle after the origin."""
    x = x.transpose(1, 2)
    x = F.avg_pool1d(F.pad(x, (1, 1), mode="replicate"), 3, stride=1)
    result = []
    for width in scales:
        if not 2 <= width <= x.size(-1):
            raise ValueError("Invalid matching scale")
        segment = x[..., -width:]
        normalized = F.normalize(segment - segment.mean(-1, keepdim=True), dim=-1, eps=1e-6)
        result.append(normalized.flatten(1))
    return result


@torch.no_grad()
def lookup(history: Tensor, bank: dict[str, Tensor], scales=(50, 20, 8),
           query_ids: Tensor | None = None, k: int = 8, local: int = 0, style: str = 'shape',
           innovation_channels: tuple[int, ...] | None = None) -> Tensor:
    """Return B x H x K neighbor features. Local matching appends two deviations.

    query_ids is mandatory for training queries. Inference never sees a query
    timestamp, future validity mask, future features or future SOH.
    """
    if history.ndim != 3 or history.shape[1:] != bank["x"].shape[1:]:
        raise ValueError("Incompatible history shape")
    if innovation_channels is not None:
        if style != "health" or not local or bank["offset"].size(1) >= history.size(1):
            raise ValueError("Innovation matching needs local SOH and more history than future steps")
        query, reference = history[..., innovation_channels], bank["x"][..., innovation_channels]
    elif style == "shape":
        query, reference = history, bank["x"]
    elif style in ("health", "trend", "legacy"):
        channels = [1, 2, 3, 6, 7, 8]
        query, reference = history[..., channels], bank["x"][..., channels]
    else:
        raise ValueError(style)
    q, b = keys(query, scales), keys(reference, scales)
    similarity = torch.stack([u @ v.T / query.size(-1) for u, v in zip(q, b)], -1)
    if style != "shape":
        # A source with a similar waveform but a very different SOH is less transferable.
        distance = (history[:, -1, 0, None] - bank["x"][None, :, -1, 0]).abs()
        similarity = similarity - .1 * distance.unsqueeze(-1)
    cost = similarity.mean(-1)[:, None, :]
    if style == "legacy":
        # Matched-bank ablation. Change only candidate ranking, leaving all
        # downstream scoring, masks, training data and DiT weights trainable.
        def centered(u):
            u = u[:, :, [0, 1, 3, 4]]
            return u - u.mean(1, keepdim=True)
        ref = centered(bank["x"])
        rank_scores = []
        for part in centered(history).split(32):
            mse = (part[:, None] - ref[None]).square().mean(2)
            rank_scores.append(-(mse + 1e-6).log().mean(-1))
        cost = torch.cat(rank_scores)[:, None, :]
    valid = bank["valid"].T[None, :, :]
    if query_ids is not None:
        valid = valid & (query_ids[:, None, None] != bank["ids"][None, None, :])
    top, idx = cost.masked_fill(~valid, -torch.inf).topk(k, dim=2)
    if not torch.isfinite(top).all():
        raise ValueError("Too few eligible cross-battery references for a lead")
    batch = torch.arange(len(history), device=history.device)[:, None, None]
    lead = torch.arange(idx.size(1), device=history.device)[None, :, None]
    offsets = bank["offset"][idx, lead]
    features = [similarity[batch, idx], offsets.unsqueeze(-1)]
    if local:
        def deviation(x):
            return x[:, -local:, 0].mean(1) - x[:, -1, 0]
        relative = deviation(bank["x"])[idx]
        if style == "trend":
            # Compare least-squares slopes from the two observed 50-cycle histories.
            t = torch.arange(history.shape[1], dtype=history.dtype, device=history.device)
            t = t - t.mean()
            t = t / t.square().sum()
            delta = (history[:, :, 0] @ t)[:, None, None] - (bank["x"][:, :, 0] @ t)[idx]
            relative = relative - .4 * (lead + 1) * delta
        features.append(relative.unsqueeze(-1))
        features.append(deviation(history)[:, None, None, None].expand_as(features[-1]))
    if innovation_channels is not None:
        # All increments end at or before the corresponding forecast origin.
        def amplitude(x):
            return x[:, :, 0].diff(dim=1).square().mean(1).sqrt()
        eps = 0.0025  # in normalized SOH units
        ratio = (amplitude(history)[:, None, None] + eps) / (amplitude(bank["x"])[idx] + eps)
        # A noisier reference should not dictate the full displacement of a quiet cell.
        gain = ratio.clamp(.25, 1.).sqrt()
        y = history[:, :, 0]
        lag = torch.stack([(y[:, k:] - y[:, :-k]).square().mean(1).sqrt()
                           for k in range(1, idx.shape[1]+1)], dim=1)
        features.extend([gain.unsqueeze(-1), lag[:, :, None, None].expand_as(features[-1])])
    return torch.cat(features, dim=-1)


class LeadMemory(nn.Module):
    """Let the original history encoder modulate scale, sharpness and anchor mass."""

    def __init__(self, dim: int, scales: int, adaptive: bool, temperature=24., anchor=.65, local=0, power=0.):
        super().__init__()
        self.temperature, self.anchor = temperature, anchor
        self.scales, self.local, self.power = scales, local, power
        self.gate = nn.Linear(dim, scales + 2) if adaptive else None
        if adaptive:
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

    def forward(self, history_embedding: Tensor, neighbors: Tensor) -> Tensor:
        similarity, offset = neighbors[..., :self.scales], neighbors[..., self.scales]
        if self.gate is None:
            logits = self.temperature * (similarity.mean(-1) - self.anchor)
        else:
            params = self.gate(history_embedding).tanh()
            weights = params[:, :-2].softmax(-1)
            similarity = (similarity * weights[:, None, None, :]).sum(-1)
            temp = self.temperature * (1 + .35 * params[:, -2, None, None])
            null = self.anchor + .1 * params[:, -1, None, None]
            logits = temp * (similarity - null)
        # The final key has displacement zero, so a poor match can attend to the anchor.
        mass = F.pad(logits, (0, 1)).softmax(-1)[..., :-1]
        drift = (mass * offset).sum(-1)
        if not self.local:
            return drift
        # Relative displacement of the two measured anchors from their local means.
        mismatch = neighbors[:, :, 0, -1] - (mass * neighbors[..., -2]).sum(-1)
        if self.power:
            match = neighbors[..., :self.scales].mean(-1).amax(-1).clamp(0., .99)
            relative_scale = (1 - match.square()).pow(self.power)
            return torch.stack([drift, mismatch, relative_scale], dim=-1)
        return torch.stack([drift, mismatch], dim=-1)


class InnovationMemory(LeadMemory):
    """Normalize reference displacements and supply historical lag energy to DiT."""

    def __init__(self, scales: int, temperature: float, anchor: float, transfer: bool = True):
        super().__init__(16, scales, False, temperature, anchor, local=3, power=1.)
        self.transfer = transfer

    def forward(self, history_embedding: Tensor, neighbors: Tensor) -> Tensor:
        # Layout: similarities, offset, reference deviation, query deviation, gain, lag RMS.
        if neighbors.size(-1) != self.scales + 5:
            raise ValueError("Missing historical increment features")
        gain = neighbors[..., -2] if self.transfer else torch.ones_like(neighbors[..., -2])
        inputs = torch.cat([neighbors[..., :self.scales],
                            neighbors[..., self.scales:self.scales+2] * gain.unsqueeze(-1),
                            neighbors[..., -3:-2]], dim=-1)
        condition = super().forward(history_embedding, inputs)
        lag = neighbors[:, :, 0, -1]
        return torch.cat([condition, lag.unsqueeze(-1)], dim=-1)
