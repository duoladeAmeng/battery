"""Conditional diffusion Transformer for one-dimensional SOH trajectories.

DiT blocks are adapted from Facebook Research DiT (CC BY-NC 4.0):
https://github.com/facebookresearch/DiT/blob/main/models.py
Copyright (c) Meta Platforms, Inc. and affiliates.
The sinusoidal timestep embedding derives from OpenAI GLIDE (MIT):
https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
Copyright (c) 2021 OpenAI.
Full upstream notices and license texts are in the repository-root LICENSE.
Adaptations include battery conditioning, one-dimensional trajectories, GELU
modulation, observed-prefix masking, and zero-initialized residual gates.
"""
from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import Attention, Mlp

def modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    """Apply channel-wise affine modulation to tokens of shape (B, T, D)."""
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size: int, frequency_embedding_size: int = 32) -> None:
        """Map sinusoidal features to the hidden width used by the DiT blocks."""
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size
        half = frequency_embedding_size // 2
        frequencies = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half)
        self.register_buffer("frequencies", frequencies, persistent=False)

    @staticmethod
    def timestep_embedding(t: Tensor, dim: int, max_period: int = 10000,
                           freqs: Tensor | None = None) -> Tensor:
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        if freqs is None:
            freqs = torch.exp(
                -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
            ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t: Tensor) -> Tensor:
        """Embed batch timesteps (B,) as hidden vectors (B, D)."""
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size, freqs=self.frequencies)
        t_emb = self.mlp(t_freq)
        return t_emb

class CNNEmbedder(nn.Module):
    """
    Embeds early-cycle conditions and randomly drops them for guidance training.
    """
    def __init__(self, input_shape: tuple[int, int, int], hidden_size: int,
                 dropout_prob: float, **block_kwargs: object) -> None:
        """Configure an encoder for capacity matrices (channels, cycles, voltage)."""
        super().__init__()

        in_channels, height, width = input_shape
        self.kernel_size = (3, 3)
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, hidden_size, self.kernel_size),
            nn.LeakyReLU(negative_slope=0.3),
            nn.AvgPool2d(self.kernel_size),
            nn.Conv2d(hidden_size, hidden_size, self.kernel_size),
            nn.LeakyReLU(negative_slope=0.3),
            nn.AvgPool2d(self.kernel_size)
        )
        H, W = self.output_shape(height, width)

        self.proj = nn.Conv2d(hidden_size, hidden_size, (H, W))
        self.act = nn.LeakyReLU(negative_slope=0.3)
        self.flatten = nn.Flatten()

        self.dropout_prob = dropout_prob
    
    def output_shape(self, H: int, W: int) -> tuple[int, int]:
        """Return spatial dimensions after two valid convolutions and poolings."""
        # conv1 output
        H, W = H - self.kernel_size[0] + 1, W - self.kernel_size[1] + 1
        # pool1 output
        H = int((H - self.kernel_size[0]) / self.kernel_size[0] + 1)
        W = int((W - self.kernel_size[1]) / self.kernel_size[1] + 1)
        # conv2 output
        H, W = H - self.kernel_size[0] + 1, W - self.kernel_size[1] + 1
        # pool2 output
        H = int((H - self.kernel_size[0]) / self.kernel_size[0] + 1)
        W = int((W - self.kernel_size[1]) / self.kernel_size[1] + 1)

        return H, W

    def token_drop(self, labels: Tensor, force_drop_ids: Tensor | None = None) -> Tensor:
        """
        Drops labels to enable classifier-free guidance.
        """
        if force_drop_ids is None:
            drop_ids = torch.rand(labels.shape[0], device=labels.device) < self.dropout_prob
        else:
            drop_ids = force_drop_ids == 1
        return labels * (1.0 - drop_ids.unsqueeze(1).float())  # Zero out dropped labels

    def forward(self, x: Tensor, train: bool, force_drop_ids: Tensor | None = None) -> Tensor:
        """Encode capacity matrices (B, C, H, W) into conditioning vectors (B, D)."""
        x = self.cnn(x)
        x = self.proj(x)
        x = self.act(x)
        x = self.flatten(x)

        use_dropout = self.dropout_prob > 0
        if (train and use_dropout) or (force_drop_ids is not None):
            x = self.token_drop(x, force_drop_ids)

        return x


class CapacityMatrixEmbedder(CNNEmbedder):
    """Encode discharge and optional charge as planes. SOH anchors the DiT prefix."""

    def __init__(self, input_shape, hidden_size, dropout_prob):
        channels, length, width = input_shape
        super().__init__((channels, length, width - 1), hidden_size, dropout_prob)
        self.planes = channels

    def forward(self, x, train, force_drop_ids=None):
        matrix = x[..., 1:]
        if self.planes > 1:
            matrix = torch.cat(matrix.chunk(self.planes, dim=-1), dim=1)
        return super().forward(matrix, train, force_drop_ids)


class TrendCNNEmbedder(nn.Module):
    """Fuse the original capacity CNN with cycle-wise degradation statistics."""

    def __init__(self, input_shape: tuple[int, int, int], hidden_size: int,
                 dropout_prob: float) -> None:
        super().__init__()
        self.cnn = CNNEmbedder(input_shape, hidden_size, dropout_prob=0.0)
        self.trend = nn.Sequential(
            nn.Conv1d(4, hidden_size, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden_size, hidden_size, kernel_size=5, padding=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
            nn.Linear(4 * hidden_size, hidden_size),
        )
        self.gate = nn.Parameter(torch.tensor(-2.0))
        self.dropout_prob = dropout_prob

    def forward(self, x: Tensor, train: bool,
                force_drop_ids: Tensor | None = None) -> Tensor:
        base = self.cnn(x, False)
        capacity = x.squeeze(1)
        mean = capacity.mean(dim=-1)
        magnitude = capacity.abs().mean(dim=-1)
        spread = capacity.std(dim=-1, unbiased=False)
        slope = F.pad(mean[:, 1:] - mean[:, :-1], (1, 0))
        statistics = torch.stack((mean, magnitude, spread, slope), dim=1) * 100.0
        condition = base + torch.sigmoid(self.gate) * self.trend(statistics)
        if (train and self.dropout_prob > 0) or force_drop_ids is not None:
            if force_drop_ids is None:
                drop = torch.rand(condition.shape[0], device=x.device) < self.dropout_prob
            else:
                drop = force_drop_ids == 1
            condition = condition * (~drop).unsqueeze(1)
        return condition


class HistoryEmbedder(nn.Module):
    """Encode a history of SOH and cycle-level health factors into DiT conditioning."""

    def __init__(self, input_shape: tuple[int, int, int], hidden_size: int,
                 dropout_prob: float) -> None:
        super().__init__()
        _, _, feature_count = input_shape
        self.network = nn.Sequential(
            nn.Conv1d(feature_count, hidden_size, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden_size, hidden_size, kernel_size=3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
            nn.Linear(hidden_size * 4, hidden_size),
        )
        self.dropout_prob = dropout_prob

    def forward(self, x: Tensor, train: bool,
                force_drop_ids: Tensor | None = None) -> Tensor:
        if x.ndim == 4:
            x = x.squeeze(1)
        condition = self.network(x.transpose(1, 2))
        if (train and self.dropout_prob > 0) or force_drop_ids is not None:
            if force_drop_ids is None:
                dropped = torch.rand(condition.shape[0], device=x.device) < self.dropout_prob
            else:
                dropped = force_drop_ids == 1
            condition = condition * (~dropped).unsqueeze(1)
        return condition


class MultiscaleTrendHistoryEmbedder(nn.Module):
    """Encode full SOH history and multiscale HF levels/changes without gating.

    The SOH trajectory has a dedicated branch. All observed HF cycles feed a
    second branch containing both standardized levels and first differences;
    short and wide kernels summarize local fluctuations and slower trends.
    Their representations are fused by a plain projection.
    """

    def __init__(self, input_shape: tuple[int, int, int], hidden_size: int,
                 dropout_prob: float, use_differences: bool = True) -> None:
        super().__init__()
        _, _, feature_count = input_shape
        if feature_count != 9:
            raise ValueError("Multiscale trend encoder expects SOH plus eight health factors")
        self.soh_encoder = HistoryEmbedder((1, input_shape[1], 1), hidden_size, 0.0)
        self.use_differences = use_differences
        self.short = nn.Conv1d(16, hidden_size, kernel_size=3, padding=1)
        self.long = nn.Conv1d(16, hidden_size, kernel_size=7, padding=3)
        self.hf_encoder = nn.Sequential(
            nn.GELU(),
            nn.Conv1d(2 * hidden_size, hidden_size, kernel_size=1),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
            nn.Linear(4 * hidden_size, hidden_size),
        )
        self.fuse = nn.Linear(2 * hidden_size, hidden_size)
        self.dropout_prob = dropout_prob

    def forward(self, x: Tensor, train: bool,
                force_drop_ids: Tensor | None = None) -> Tensor:
        if x.ndim == 4:
            x = x.squeeze(1)
        base = self.soh_encoder(x[:, :, :1], False)
        factors = x[:, :, 1:]
        changes = F.pad(factors[:, 1:] - factors[:, :-1], (0, 0, 1, 0))
        if not self.use_differences:
            changes = torch.zeros_like(changes)
        hf_sequence = torch.cat((factors, changes), dim=-1).transpose(1, 2)
        encoded_hf = self.hf_encoder(torch.cat((self.short(hf_sequence),
                                                self.long(hf_sequence)), dim=1))
        condition = self.fuse(torch.cat((base, encoded_hf), dim=1))
        if (train and self.dropout_prob > 0) or force_drop_ids is not None:
            if force_drop_ids is None:
                dropped = torch.rand(condition.shape[0], device=x.device) < self.dropout_prob
            else:
                dropped = force_drop_ids == 1
            condition = condition * (~dropped).unsqueeze(1)
        return condition


class HorizonTrendConditioner(nn.Module):
    """Produce a distinct causal trend embedding for each future SOH step."""

    def __init__(self, hidden_size: int, future_length: int) -> None:
        super().__init__()
        self.future_length = future_length
        self.network = nn.Sequential(nn.Linear(20, hidden_size), nn.GELU(),
                                     nn.Linear(hidden_size, hidden_size))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, history: Tensor) -> Tensor:
        if history.ndim == 4:
            history = history.squeeze(1)
        if history.shape[-1] != 9:
            raise ValueError("Horizon trend conditioning requires SOH and eight HFs")
        soh = history[:, :, 0]
        factors = history[:, :, 1:]
        recent = min(8, history.shape[1])
        state = torch.cat((soh[:, -1:],
                           (soh[:, -1:] - soh[:, -recent].unsqueeze(1)) / max(recent - 1, 1),
                           factors[:, -1], factors[:, -1] - factors[:, 0]), dim=1)
        horizon = torch.arange(1, self.future_length + 1, device=history.device,
                               dtype=history.dtype).view(1, -1, 1) / self.future_length
        horizon = horizon.expand(len(history), -1, -1)
        features = torch.cat((state.unsqueeze(1).expand(-1, self.future_length, -1),
                              horizon, horizon.square()), dim=-1)
        return self.network(features)


class StateGatedHistoryEmbedder(nn.Module):
    """SOH-anchored condition with state-dependent health-factor correction.

    The gate sees only the observed SOH level, slope and volatility. Health
    factors enter through their latest value and recent change, preventing the
    extra branch from replacing the SOH history representation outright.
    """

    def __init__(self, input_shape: tuple[int, int, int], hidden_size: int,
                 dropout_prob: float, use_factor_delta: bool = True,
                 fixed_gate: bool = False) -> None:
        super().__init__()
        _, _, feature_count = input_shape
        if feature_count != 9:
            raise ValueError("State-gated history encoder expects SOH plus eight health factors")
        self.soh_encoder = HistoryEmbedder((1, input_shape[1], 1), hidden_size, 0.0)
        self.use_factor_delta = use_factor_delta
        self.factor_encoder = nn.Sequential(
            nn.Linear(16 if use_factor_delta else 8, hidden_size), nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.fixed_gate = fixed_gate
        if fixed_gate:
            self.gate_logit = nn.Parameter(torch.tensor(-2.0))
        else:
            self.state_gate = nn.Sequential(
                nn.Linear(3, hidden_size), nn.GELU(),
                nn.Linear(hidden_size, 1),
            )
            nn.init.zeros_(self.state_gate[-1].weight)
            nn.init.constant_(self.state_gate[-1].bias, -2.0)
        self.dropout_prob = dropout_prob

    def gate_values(self, x: Tensor) -> Tensor:
        """Return the causal HF gate for each history, for analysis."""
        if x.ndim == 4:
            x = x.squeeze(1)
        if self.fixed_gate:
            return torch.sigmoid(self.gate_logit).expand(x.shape[0])
        soh = x[:, :, 0]
        recent = soh[:, -8:]
        state = torch.stack((soh[:, -1],
                             recent[:, -1] - recent[:, 0],
                             recent.std(dim=1, unbiased=False)), dim=1)
        return torch.sigmoid(self.state_gate(state)).squeeze(-1)

    def forward(self, x: Tensor, train: bool,
                force_drop_ids: Tensor | None = None) -> Tensor:
        if x.ndim == 4:
            x = x.squeeze(1)
        soh = x[:, :, :1]
        base = self.soh_encoder(soh, False)
        factors = x[:, :, 1:]
        factor_state = (torch.cat((factors[:, -1], factors[:, -1] - factors[:, 0]), dim=1)
                        if self.use_factor_delta else factors[:, -1])
        correction = self.gate_values(x).unsqueeze(1) * self.factor_encoder(factor_state)
        condition = base + correction
        if (train and self.dropout_prob > 0) or force_drop_ids is not None:
            if force_drop_ids is None:
                dropped = torch.rand(condition.shape[0], device=x.device) < self.dropout_prob
            else:
                dropped = force_drop_ids == 1
            condition = condition * (~dropped).unsqueeze(1)
        return condition

class DiTBlock(nn.Module):
    """
    A DiT block with adaptive layer normalization and residual gates.

    Residual gates start at zero, so a new block initially acts as the identity.
    Other parameters retain their PyTorch initialization.
    """
    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float = 4.0,
                 **block_kwargs: object) -> None:
        """Configure self-attention, MLP, and six conditioning modulation vectors."""
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, **block_kwargs)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        self.adaLN_modulation = nn.Sequential(
            nn.GELU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )
        # Chunk order: shift, scale, gate for attention, then for the MLP.
        modulation = self.adaLN_modulation[-1]
        for start in (2 * hidden_size, 5 * hidden_size):
            nn.init.zeros_(modulation.weight[start:start + hidden_size])
            nn.init.zeros_(modulation.bias[start:start + hidden_size])

    def forward(self, x: Tensor, c: Tensor, attn_mask: Tensor | None = None) -> Tensor:
        """Update tokens (B, T, D) conditioned on global embeddings (B, D)."""
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        query = modulate(self.norm1(x), shift_msa, scale_msa)
        update = self.attn(query) if attn_mask is None else self.attn(query, attn_mask=attn_mask)
        x = x + gate_msa.unsqueeze(1) * update
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x
    
class FinalLayer(nn.Module):
    """
    The final layer of DiT.
    """
    def __init__(self, hidden_size: int, patch_size: int, out_channels: int) -> None:
        """Create the conditioned projection from hidden tokens to output values."""
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.GELU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        """Project tokens (B, T, D) using global conditioning vectors (B, D)."""
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x

class HistoryCrossAttention(nn.Module):
    """Condition each future position on the observed history with learned attention."""
    def __init__(self, channels, width, length, horizon):
        super().__init__()
        self.project = nn.Linear(channels * 2, width)
        self.attention = nn.MultiheadAttention(width, 1, batch_first=True)
        self.gate = nn.Parameter(torch.zeros(width))
        position = torch.from_numpy(get_1d_sincos_pos_embed(width, length + horizon)).float()
        self.register_buffer("history_position", position[:length])
        self.register_buffer("queries", position[length:])

    def forward(self, history):
        history = history.squeeze(1)
        delta = torch.diff(history, dim=1, prepend=history[:, :1])
        tokens = self.project(torch.cat((history, delta), dim=-1)) + self.history_position
        queries = self.queries.expand(len(tokens), -1, -1)
        context, _ = self.attention(queries, tokens, tokens, need_weights=False)
        return context * self.gate.tanh()


class OffsetVelocity(nn.Module):
    """Factor the Gaussian part of the affine flow out of the learned velocity.

    At step k the training offsets have RMS s_k. Along the linear path
    x_t = (1-t) z + t y the corresponding second moment is v=(1-t)^2+t^2 s_k^2.
    The skip term is the linear least-squares projection of y-z onto x_t.
    """
    def __init__(self, offset_rms: Tensor):
        super().__init__()
        self.register_buffer("rms", offset_rms.detach().float().clamp_min(1e-3))

    def forward(self, state: Tensor, time: Tensor, residual: Tensor) -> Tensor:
        time = time.reshape(-1, 1)
        variance = (1 - time).square() + (time * self.rms).square()
        slope = (time * self.rms.square() - (1 - time)) / variance
        return slope * state + self.rms * residual / variance.sqrt()


class DiT(nn.Module):
    """Predict a flow vector or diffusion noise for normalized SOH sequences.

    Inputs are trajectories (B, T), timesteps (B,), and capacity matrices
    (B, H, W) or (B, 1, H, W). The observed prefix is masked in the output.
    """
    def __init__(
        self,
        input_dim: int = 256,
        input_shape: tuple[int, int, int] = (1, 100, 100),
        num_channels: int = 16,
        num_blocks: int = 4,
        num_heads: int = 1,
        mlp_ratio: float = 4.0,
        class_dropout_prob: float = 0.0,
        mask_size: int = 10,
        encoder: str = "cnn",
        horizon_conditioning: bool = False,
        history_attention: bool = False,
        offset_rms: Tensor | None = None,
        reference_attention: nn.Module | None = None,
    ) -> None:
        """Configure model dimensions and the number of observed SOH points."""
        super().__init__()

        self.t_embedder = TimestepEmbedder(num_channels)
        self.pos_embed = nn.Parameter(torch.zeros(1, input_dim, num_channels), requires_grad=False)
        pos_embed = get_1d_sincos_pos_embed(num_channels, input_dim)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        if encoder == "cnn":
            self.y_embedder = CNNEmbedder(input_shape, num_channels, class_dropout_prob)
        elif encoder == "capacity":
            self.y_embedder = CapacityMatrixEmbedder(input_shape, num_channels, class_dropout_prob)
        elif encoder == "trend":
            self.y_embedder = TrendCNNEmbedder(input_shape, num_channels, class_dropout_prob)
        elif encoder == "history":
            self.y_embedder = HistoryEmbedder(input_shape, num_channels, class_dropout_prob)
        elif encoder == "history_gated":
            self.y_embedder = StateGatedHistoryEmbedder(input_shape, num_channels, class_dropout_prob)
        elif encoder == "history_gated_current":
            self.y_embedder = StateGatedHistoryEmbedder(
                input_shape, num_channels, class_dropout_prob, use_factor_delta=False)
        elif encoder == "history_fixed_current":
            self.y_embedder = StateGatedHistoryEmbedder(
                input_shape, num_channels, class_dropout_prob,
                use_factor_delta=False, fixed_gate=True)
        elif encoder == "history_fixed_delta":
            self.y_embedder = StateGatedHistoryEmbedder(
                input_shape, num_channels, class_dropout_prob,
                use_factor_delta=True, fixed_gate=True)
        elif encoder == "multiscale_trend":
            self.y_embedder = MultiscaleTrendHistoryEmbedder(
                input_shape, num_channels, class_dropout_prob)
        elif encoder == "multiscale_level":
            self.y_embedder = MultiscaleTrendHistoryEmbedder(
                input_shape, num_channels, class_dropout_prob,
                use_differences=False)
        else:
            raise ValueError(f"Unknown capacity encoder: {encoder}")

        self.blocks = nn.ModuleList([DiTBlock(num_channels, num_heads, mlp_ratio=mlp_ratio) for _ in range(num_blocks)])

        self.final = FinalLayer(num_channels, 1, 1)
        self.first = nn.Conv1d(1, num_channels, kernel_size=1, padding="same")
        self.horizon_conditioner = (HorizonTrendConditioner(num_channels, input_dim - mask_size)
                                    if horizon_conditioning else None)
        self.mask_size = mask_size

        self.register_buffer("mask", torch.ones(1, input_dim), persistent=False)
        self.mask[:, :mask_size] = 0.0  # Keep the supplied observed SOH prefix unchanged.
        self.reference_attention = reference_attention
        self.match_embedder = None
        self.dispersion_gate = False
        self.lag_precision = 0.
        self.offset_velocity = None
        if offset_rms is not None:
            if offset_rms.shape != (input_dim - mask_size,) or not torch.isfinite(offset_rms).all():
                raise ValueError("Expected a finite training RMS for each forecast step")
            self.offset_velocity = OffsetVelocity(offset_rms)
    
        if history_attention:
            if horizon_conditioning:
                raise ValueError("Select one future-token conditioner")
            self.horizon_conditioner = HistoryCrossAttention(input_shape[-1], num_channels,
                                                           mask_size, input_dim - mask_size)

    def velocity(self, state: Tensor, time: Tensor, output: Tensor) -> Tensor:
        if self.offset_velocity is None:
            return output * self.mask.to(state.device)
        prefix = state[:, :self.mask_size]
        future = self.offset_velocity(state[:, self.mask_size:], time, output[:, self.mask_size:])
        return torch.cat((torch.zeros_like(prefix), future), dim=1)

    def field(self, x: Tensor, t: Tensor, embedding: Tensor, tokens: Tensor | None = None,
              drift: Tensor | None = None, return_residual: bool = False,
              target_mask: Tensor | None = None):
        """Condition the affine flow in a moving frame, at every integration time."""
        if (self.reference_attention is None) != (drift is None):
            raise ValueError("Drift and reference attention must be enabled together")
        mismatch, relative_scale, lag_factor = None, None, None
        if drift is not None:
            if drift.ndim == 3:
                if drift.shape[-1] == 4:
                    drift, mismatch, relative_scale, lag = drift.unbind(-1)
                    # Add precision from the history of the query at the matching lag.
                    # Bound its influence for constant or nearly constant histories.
                    ratio = self.offset_velocity.rms / lag.clamp_min(1e-3)
                    lag_factor = torch.rsqrt(1. + self.lag_precision * ratio.square()).clamp_min(.25)
                elif drift.shape[-1] == 3:
                    drift, mismatch, relative_scale = drift.unbind(-1)
                else:
                    drift, mismatch = drift.unbind(-1)
            if self.dispersion_gate:
                drift = drift + .5 * mismatch
            translation = F.pad(drift, (self.mask_size, 0))
            x = x - t.reshape(-1, 1) * translation
        h = self.first(x.unsqueeze(1)).transpose(1, 2) + self.pos_embed
        if self.match_embedder is not None:
            rms = self.offset_velocity.rms
            features = torch.stack([drift / rms, mismatch / rms, relative_scale], dim=-1)
            if lag_factor is not None:
                features = torch.cat([features, lag_factor.unsqueeze(-1)], dim=-1)
            local_tokens = self.match_embedder(features)
            tokens = local_tokens if tokens is None else tokens + local_tokens
        if tokens is not None:
            h = torch.cat((h[:, :self.mask_size], h[:, self.mask_size:] + tokens), dim=1)
        condition = self.t_embedder(t) + embedding
        # A missing target cannot contribute a key or value to any layer.
        # The history stays visible. During generation every future token is active.
        attn_mask = None
        if target_mask is not None:
            attn_mask = F.pad(target_mask, (self.mask_size, 0), value=True)[:, None, None, :]
        for transformer in self.blocks:
            h = transformer(h, condition, attn_mask)
        out = self.final(h, condition).squeeze(-1)
        if mismatch is not None:
            # For a Gaussian affine bridge, translating its endpoint by d adds
            # (1 - t*slope) d to the velocity. The DiT gate learns how much
            # of the local, signed mismatch to transport at each state/time.
            step = t.reshape(-1, 1)
            scale = self.offset_velocity.rms
            if relative_scale is not None:
                scale = scale * relative_scale
            if lag_factor is not None:
                scale = scale * lag_factor
            gate = out[:, self.mask_size:].sigmoid()
            if self.dispersion_gate:
                # Bound the conditional scale on both sides of the match prior.
                # With a constant gate of 1/2 this exactly recovers that prior.
                scale = scale * torch.exp(2. * (gate - .5))
            var = (1 - step).square() + (step * scale).square()
            slope = (step * scale.square() - (1 - step)) / var
            future = slope * x[:, self.mask_size:]
            if not self.dispersion_gate:
                future = future + (1 - step * slope) * gate * mismatch
            velocity = F.pad(future, (self.mask_size, 0))
        else:
            velocity = self.velocity(x, t, out)
        if drift is not None:
            velocity = velocity + translation
        if return_residual:
            if self.dispersion_gate:
                # Predicted endpoint displacement relative to the moving frame.
                return velocity, x[:, self.mask_size:] + (1 - step) * future
            return velocity, out[:, self.mask_size:]
        return velocity

    def forward(self, x: Tensor, t: Tensor, c: Tensor,
                force_drop_ids: Tensor | None = None, *, neighbors: Tensor | None = None,
                return_residual: bool = False, target_mask: Tensor | None = None):
        """Return a masked prediction with the same (B, T) shape as x."""
        if c.ndim == 3:
            c = c.unsqueeze(1)
        tokens = None
        if self.horizon_conditioner is not None:
            tokens = self.horizon_conditioner(c)
            if force_drop_ids is not None and isinstance(self.horizon_conditioner, HistoryCrossAttention):
                tokens = tokens * (1 - force_drop_ids[:, None, None])
        embedding = self.y_embedder(c, self.training, force_drop_ids=force_drop_ids)
        drift = None
        if self.reference_attention is not None:
            if neighbors is None:
                raise ValueError("Missing lead-specific memory")
            drift = self.reference_attention(embedding, neighbors)
        return self.field(x, t, embedding, tokens, drift, return_residual, target_mask)

    def forward_with_guidance(self, x: Tensor, t: Tensor, c: Tensor,
                              guidance_scale: float) -> Tensor:
        """Combine conditional and unconditional predictions; scale 1 is conditional."""
        guidance_scale = float(guidance_scale)
        if guidance_scale == 1.0:
            return self.forward(x, t, c)

        batch_size = x.shape[0]
        x_in = torch.cat([x, x], dim=0)
        t_in = torch.cat([t, t], dim=0)
        c_in = torch.cat([c, c], dim=0)
        force_drop_ids = torch.cat(
            [
                torch.zeros(batch_size, device=x.device, dtype=torch.long),
                torch.ones(batch_size, device=x.device, dtype=torch.long),
            ],
            dim=0,
        )

        pred_cond, pred_uncond = self.forward(
            x_in, t_in, c_in, force_drop_ids=force_drop_ids
        ).chunk(2, dim=0)
        return pred_uncond + guidance_scale * (pred_cond - pred_uncond)
    
class InitializerNet(nn.Module):
    """Insert observed normalized SOH values into a noise trajectory prefix."""
    def __init__(self, input_dim: int = 256, mask_size: int = 10) -> None:
        """Mask the first mask_size entries in trajectories of length input_dim."""
        super().__init__()
        self.mask = torch.ones(input_dim).unsqueeze(0)
        self.mask[:, :mask_size] = 0  
        self.mask_size = mask_size
        
    def forward(self, z: Tensor, x: Tensor, c: Tensor) -> Tensor:
        """Combine noise (B, T) with observed SOH (B, mask_size); c is unused."""
        x = F.pad(x, (0, z.shape[-1] - x.shape[-1]), 'constant', 0.0)  # Pad x to match output length
        return z * self.mask.to(z.device) + x 
    
def get_1d_sincos_pos_embed(embed_dim: int, input_dim: int) -> NDArray[np.float64]:
    """Return sinusoidal positional features with shape (input_dim, embed_dim)."""
    pos = np.arange(input_dim, dtype=np.float32)
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out) # (M, D/2)
    emb_cos = np.cos(out) # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


class AnchorTrendFlowModel(DiT):
    """DiT backbone with multiscale trend history and optional horizon conditioning."""
