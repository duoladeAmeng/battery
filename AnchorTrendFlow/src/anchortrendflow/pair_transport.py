"""Conditional affine velocity field transporting matched training trajectories."""
import torch
from torch import nn

from anchortrendflow.models.dit import MultiscaleTrendHistoryEmbedder


class PairTransport(nn.Module):
    def __init__(self, bank_size, length=16, horizon=20, gate_range=0.1):
        super().__init__()
        self.register_buffer("bank", torch.zeros(bank_size, length, 9))
        self.register_buffer("offset", torch.zeros(bank_size, horizon))
        self.register_buffer("jacobian", torch.zeros(length, horizon))
        self.register_buffer("gate_range", torch.tensor(gate_range))
        self.encoder = MultiscaleTrendHistoryEmbedder((1, length, 9), 16, 0.0)
        self.gates = nn.Linear(16, 2)
        nn.init.zeros_(self.gates.weight)
        nn.init.zeros_(self.gates.bias)

    def neighbors(self, history, count, eligible=None):
        channels = [0, 1, 3, 4]
        query = history[:, :, channels]
        keys = self.bank[:, :, channels]
        delta = ((query - query.mean(1, keepdim=True))[:, None] -
                 (keys - keys.mean(1, keepdim=True))[None])
        logdist = (delta.square().mean(2) + 1e-6).log().mean(-1)
        if eligible is not None:
            logdist = logdist.masked_fill(~eligible, torch.inf)
        value, index = logdist.topk(count, largest=False)
        weights = torch.softmax(-2 * value, dim=1)
        diff = history[:, None, :, 0] - self.bank[index, :, 0]
        diff = diff - diff.mean(-1, keepdim=True)
        return index, weights, diff

    @torch.no_grad()
    def fit_bank(self, history, offset, battery):
        self.bank.copy_(history)
        self.offset.copy_(offset)
        eligible = battery[:, None] != battery
        if eligible.sum(1).min() < 12:
            raise ValueError("Need 12 eligible histories from other training cells")
        index, weight, diff = self.neighbors(history, 12, eligible)
        # Ridge estimate of the local displacement, pooled over cross-cell pairs.
        design = (diff * weight.sqrt().unsqueeze(-1)).flatten(0, 1)
        target = ((offset[:, None] - offset[index]) * weight.sqrt().unsqueeze(-1)).flatten(0, 1)
        self.jacobian.copy_(torch.linalg.solve(
            design.T @ design + torch.eye(design.shape[-1], device=design.device), design.T @ target))
        return index, weight, diff

    def parameters_for_pairs(self, history, diff):
        gates = self.gates(self.encoder(history, train=self.training))
        drift = (diff @ self.jacobian) * (1 + self.gate_range * gates[:, :1].tanh()).unsqueeze(1)
        source_sd = (diff.square().mean(-1, keepdim=True) + 1e-6).sqrt()
        target_sd = source_sd * (0.1 + 1.9 * gates[:, 1:].sigmoid()).unsqueeze(1)
        return drift, source_sd, target_sd

    def flow_loss(self, history, offset, index, weight, diff):
        # Coordinates relative to each donor offset. Independent endpoints yield
        # a straight interpolation with marginal variance (1-t)^2 s0^2 + t^2 s1^2.
        drift, source_sd, target_sd = self.parameters_for_pairs(history, diff)
        target = offset[:, None] - self.offset[index]
        source = torch.randn_like(target) * source_sd
        t = torch.rand_like(source[:, :, :1])
        state = (1 - t) * source + t * target
        var = ((1 - t) * source_sd).square() + (t * target_sd).square()
        rate = (t * target_sd.square() - (1 - t) * source_sd.square()) / var
        velocity = drift + rate * (state - t * drift)
        return ((velocity - (target - source)).square().mean(-1) * weight).sum(1).mean()

    def forecast(self, history, draws, generator):
        index, weight, diff = self.neighbors(history, 3)
        drift, _, target_sd = self.parameters_for_pairs(history, diff)
        w = weight.unsqueeze(-1)
        reference = (self.offset[index] * w).sum(1)
        location = reference + (w * drift).sum(1)
        # Exact endpoint of the affine ODE, using independent noises for donors.
        sd = ((w * target_sd).square().sum(1)).sqrt()
        noise = torch.randn((draws, *location.shape), generator=generator, device=history.device)
        return location + sd * noise, reference, location

