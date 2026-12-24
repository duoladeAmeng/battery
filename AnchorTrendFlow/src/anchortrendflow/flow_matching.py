"""One conditional flow-matching optimizer step."""
from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from anchortrendflow.models.dit import DiT, InitializerNet
from flow_matching.path import AffineProbPath

def train_step(
    model: DiT,
    initializer: InitializerNet,
    batch: Mapping[str, Tensor],
    path: AffineProbPath,
    optim: Optimizer,
    lr_scheduler: LRScheduler,
    device: str | torch.device,
    kinetic_penalty: float = 0.0,
    anchor_penalty: Tensor | None = None,
    graph_cache: dict | None = None,
) -> float:
    """Fit a flow step. Optional target_mask is Boolean [batch, horizon].

    Only the prefix is observed at inference. Target availability is consumed
    exclusively here, when constructing and scoring the training path.
    """
    optim.zero_grad()
    x_1 = batch["label"].to(device)
    c = batch["feature"].to(device)
    z = torch.randn_like(x_1)
    start = initializer.mask_size
    x_0 = initializer(z, x_1[:, :start], c)
    t = torch.rand(x_1.shape[0]).to(device)

    mask = batch.get("target_mask")
    if mask is not None:
        mask = mask.to(device)
        if mask.dtype != torch.bool or mask.shape != x_1[:, start:].shape:
            raise ValueError("Expected a Boolean target_mask with one column per forecast step")
        if not mask.any(1).all():
            raise ValueError("Every training sample must have at least one observed target")
        # Never interpolate toward a missing label, even if its storage contains NaN.
        # Under CondOT, matching the two endpoints leaves these coordinates stationary.
        future = torch.where(mask, x_1[:, start:], x_0[:, start:])
        x_1 = torch.cat((x_1[:, :start], future), dim=1)
    if "lead_weight" in batch and mask is None:
        raise ValueError("lead_weight requires target_mask")
    if "neighbors" in batch and "residual_penalty" not in batch:
        raise ValueError("Set residual_penalty to zero to disable regularization")

    sample = path.sample(t=t, x_0=x_0, x_1=x_1)
    inputs = dict(state=sample.x_t, time=sample.t, context=c, velocity=sample.dx_t)
    if mask is not None:
        inputs["target_mask"] = mask
    for key in ("residual_penalty", "neighbors", "lead_weight"):
        if key in batch:
            inputs[key] = batch[key].to(device)
    if graph_cache is None:
        loss = _flow_loss(model, inputs, kinetic_penalty, anchor_penalty)
        loss.backward()
    else:
        # Captured graphs depend on which optional tensors were provided.
        key = (len(c), tuple(inputs))
        if key not in graph_cache:
            graph_cache[key] = _TrainingGraph(model, inputs, kinetic_penalty, anchor_penalty)
        loss = graph_cache[key].replay(inputs)
    optim.step()
    lr_scheduler.step()
    return loss.item()


def _flow_loss(model, inputs, kinetic_penalty, anchor_penalty):
    state, time = inputs["state"], inputs["time"]
    context, velocity = inputs["context"], inputs["velocity"]
    mask = inputs.get("target_mask")
    penalty = inputs.get("residual_penalty")
    kwargs = {} if mask is None else {"target_mask": mask}
    if penalty is not None:
        pred, residual = model(state, time, context, neighbors=inputs.get("neighbors"),
                               return_residual=True, **kwargs)
    else:
        pred = model(state, time, context, **kwargs)

    future = slice(model.mask_size, None)
    if mask is not None:
        weights = mask.to(pred.dtype)
        if "lead_weight" in inputs:
            weights = weights * inputs["lead_weight"]
        # Preserve the original H/(L+H) scale when all targets are observed.
        # Both the velocity loss and every auxiliary penalty use the same support.
        error = (pred[:, future] - velocity[:, future]).square()
        if penalty is not None:
            error = error + penalty * residual.square()
        if kinetic_penalty:
            error = error + kinetic_penalty * pred[:, future].square()
        if anchor_penalty is not None:
            endpoint = state[:, future] + (1 - time[:, None]) * pred[:, future]
            error = error + anchor_penalty * endpoint.square()
        return (weights * error).sum() / weights.sum() * (mask.size(1) / pred.size(1))

    loss = torch.pow(pred - velocity, 2).mean()
    if penalty is not None:
        loss = loss + (penalty * residual.square()).sum() / pred.numel()
    if kinetic_penalty:
        loss = loss + kinetic_penalty * pred.square().mean()
    if anchor_penalty is not None:
        endpoint = state[:, future] + (1 - time[:, None]) * pred[:, future]
        loss = loss + (anchor_penalty * endpoint.square()).sum() / pred.numel()
    return loss


class _TrainingGraph:
    """Capture only deterministic forward/backward for a fixed batch shape."""

    def __init__(self, model, inputs, kinetic_penalty, anchor_penalty):
        # Keep the device pointer used by the captured loss alive across batches.
        self.anchor_penalty = anchor_penalty
        self.inputs = {k: v.clone() for k, v in inputs.items()}
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                model.zero_grad(set_to_none=True)
                _flow_loss(model, self.inputs, kinetic_penalty, anchor_penalty).backward()
        torch.cuda.current_stream().wait_stream(stream)
        model.zero_grad(set_to_none=True)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.loss = _flow_loss(model, self.inputs, kinetic_penalty, anchor_penalty)
            self.loss.backward()
        self.loss = self.loss.detach()
        self.gradients = [(p, p.grad) for p in model.parameters() if p.grad is not None]

    def replay(self, inputs):
        for key, dest in self.inputs.items():
            dest.copy_(inputs[key])
        self.graph.replay()
        for parameter, gradient in self.gradients:
            parameter.grad = gradient
        return self.loss




class TrajectoryInitializer(InitializerNet):
    """Start the transport at the empirical Gaussian of anchored training paths."""

    def __init__(self, input_dim: int, mask_size: int):
        super().__init__(input_dim, mask_size)
        horizon = input_dim - mask_size
        self.register_buffer("mean", torch.zeros(horizon))
        self.register_buffer("factor", torch.eye(horizon))

    @torch.no_grad()
    def fit(self, offsets: Tensor) -> None:
        covariance = torch.cov(offsets.T)
        # Shrink towards a diagonal covariance for overlapping training windows.
        covariance = 0.75 * covariance + 0.25 * covariance.diag().diag()
        covariance = covariance + 1e-6 * torch.eye(len(covariance), device=offsets.device)
        self.mean.copy_(offsets.mean(dim=0))
        self.factor.copy_(torch.linalg.cholesky(covariance))

    def forward(self, z: Tensor, x: Tensor, c: Tensor) -> Tensor:
        future = self.mean + z[:, self.mask_size:] @ self.factor.T
        return torch.cat((x, future), dim=1)


class AnalogTrajectoryInitializer(TrajectoryInitializer):
    """Gaussian source centered on training offsets with similar SOH histories."""

    def __init__(self, input_dim: int, mask_size: int, bank_size: int):
        super().__init__(input_dim, mask_size)
        self.register_buffer("keys", torch.zeros(bank_size, mask_size))
        self.register_buffer("offsets", torch.zeros(bank_size, input_dim - mask_size))

    def center(self, history: Tensor, eligible: Tensor | None = None) -> Tensor:
        query = history - history.mean(dim=1, keepdim=True)
        distance = (query[:, None] - self.keys).square().mean(dim=-1)
        if eligible is not None:
            distance = distance.masked_fill(~eligible, float("inf"))
        nearest, index = distance.topk(3, largest=False)
        weights = (nearest + 1e-6).reciprocal()
        weights = weights / weights.sum(dim=1, keepdim=True)
        return (self.offsets[index] * weights.unsqueeze(-1)).sum(dim=1)

    @torch.no_grad()
    def fit_bank(self, history: Tensor, offsets: Tensor, battery: Tensor) -> Tensor:
        self.keys.copy_(history - history.mean(dim=1, keepdim=True))
        self.offsets.copy_(offsets)
        eligible = battery[:, None] != battery
        if eligible.sum(dim=1).min().item() < 3:
            raise ValueError("Each training history needs three windows from other batteries")
        center = self.center(history, eligible)
        self.fit(offsets - center)
        return center
