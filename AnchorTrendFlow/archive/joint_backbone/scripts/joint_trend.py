"""Joint conditional Gaussian trajectory model for standardized L50 windows."""
import torch
from torch import nn
from anchortrendflow.models.dit import DiTBlock


class JointTrendModel(nn.Module):
    """Use one backbone and a smooth temporal basis for all forty leads."""

    def __init__(self, encoder="trend", width=32):
        super().__init__()
        self.encoder = encoder
        self.embed = nn.Sequential(nn.Linear(9 * 8, width), nn.SiLU(),
                                   nn.Linear(width, width), nn.LayerNorm(width))
        if encoder == "attention":
            self.patch = nn.Linear(5 * 9, width)
            self.position = nn.Parameter(torch.zeros(1, 10, width))
            self.block = DiTBlock(width, 2)
        # Basis coefficients and marginal noise scales are trained jointly.
        self.readout = nn.Linear(width, 5)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)
        lead = torch.arange(1, 41, dtype=torch.float32)
        self.register_buffer("basis", torch.stack([
            torch.ones_like(lead), lead / 40, 1 - torch.exp(-lead / 4),
            (lead / 40).square()
        ]))

    def forward(self, history):
        recent = history[:, -1]
        trends = [recent]
        for length in (2, 4, 8, 16, 25, 40, 50):
            trends.append(history[:, -length:].mean(dim=1) - recent)
        context = self.embed(torch.cat(trends, dim=1))
        if self.encoder == "attention":
            patches = (history - recent[:, None]).reshape(len(history), 10, 45)
            tokens = self.patch(patches) + self.position
            context = context + self.block(tokens, context).mean(dim=1)
        params = self.readout(context)
        offsets = params[:, :4] @ self.basis
        scale = torch.nn.functional.softplus(params[:, 4:5] - 2) + 0.005
        return recent[:, :1] + offsets, scale


class DecayTrendModel(nn.Module):
    """Predict cumulative SOH changes by integrating learned decaying rates."""

    def __init__(self, adaptive=False):
        super().__init__()
        self.rates = nn.Parameter(torch.zeros(6, 3))
        self.drift = nn.Parameter(torch.zeros(3))
        self.log_times = nn.Parameter(torch.tensor([0.0, 1.8, 4.0]))
        self.log_noise = nn.Parameter(torch.tensor(-2.0))
        self.gates = nn.Sequential(nn.Linear(12, 16), nn.Tanh(), nn.Linear(16, 18)) if adaptive else None
        if self.gates is not None:
            nn.init.zeros_(self.gates[-1].weight)
            nn.init.zeros_(self.gates[-1].bias)
        self.register_buffer("leads", torch.arange(1, 41, dtype=torch.float32))

    def forward(self, history):
        soh = history[:, :, 0]
        last = soh[:, -1:]
        slopes = []
        for lag in (1, 2, 4, 8, 16, 32):
            # Endpoint-to-recent-mean slope, in normalized SOH per cycle.
            slopes.append((last - soh[:, -lag-1:-1].mean(1, keepdim=True)) * (2 / (lag + 1)))
        slopes = torch.cat(slopes, dim=1)
        rates = self.rates.unsqueeze(0)
        if self.gates is not None:
            hf = history[:, :, [1, 3, 4]]
            state = torch.cat([slopes, hf[:, -1], hf[:, -1] - hf[:, -8:].mean(1)], dim=1)
            rates = rates + .25 * self.gates(state).reshape(-1, 6, 3)
        amplitude = (slopes[:, :, None] * rates).sum(1) + self.drift
        times = self.log_times.exp().clamp(.25, 200)[:, None]
        basis = -times * torch.expm1(-self.leads[None] / times)
        center = last + amplitude @ basis
        sigma = torch.nn.functional.softplus(self.log_noise).expand(len(history), 1)
        return center, sigma
