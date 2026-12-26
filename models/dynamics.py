"""Latent-space Dynamics Models with exact O(1) single-step recurrent inference.

Implements:
  - SimNorm        : TD-MPC2 simplicial normalization preventing latent norm explosion
  - Mamba2Dynamics : Pure-PyTorch Selective State Space Model (Mamba-2 / SSD style)
                     with depthwise causal conv + input-dependent selective decay A_t,
                     B_t, C_t and exact O(1) per-step state update `step(z_t, a_t, h_t)`
  - GRUDynamics    : 2~4 layer residual GRU dynamics with O(1) single-step `step()`
  - MLPDynamics    : TD-MPC2 residual MLP dynamics baseline

All tensors follow explicit shape annotations:
  z_t : (B, D_z)
  a_t : (B, D_a)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimNorm(nn.Module):
    """Simplicial Normalization (TD-MPC2): groups latent vector into blocks of size V
    and applies softmax inside each group so ||z|| stays bounded during K-step rollouts.
    """

    def __init__(self, simnorm_dim: int = 8) -> None:
        super().__init__()
        self.simnorm_dim = int(simnorm_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., D_z) where D_z % simnorm_dim == 0
        shape = x.shape
        x = x.view(*shape[:-1], -1, self.simnorm_dim)
        x = F.softmax(x, dim=-1)
        return x.view(*shape)


@dataclass
class Mamba2LayerState:
    conv_state: torch.Tensor  # (B, d_inner, conv_kernel - 1)
    ssm_state: torch.Tensor   # (B, d_inner, d_state)


class Mamba2Block(nn.Module):
    """Pure-PyTorch Selective State Space (Mamba-2 / SSD) residual block.

    Supports exact O(1) single-step recurrent state update:
      conv_state : (B, d_inner, K-1)
      ssm_state  : (B, d_inner, d_state)
    Fully compatible with CUDA 13 / Blackwell (SM 12.0) and native torch.bfloat16 AMP.
    """

    def __init__(
        self,
        d_model: int = 384,
        d_state: int = 64,
        expand: int = 2,
        conv_kernel: int = 4,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.d_inner = int(d_model * expand)
        self.conv_kernel = int(conv_kernel)

        self.norm = nn.LayerNorm(self.d_model)
        # Input projection produces (x_branch, gate_branch)
        self.in_proj = nn.Linear(self.d_model, 2 * self.d_inner, bias=False)
        # Depthwise causal 1D conv weights stored explicitly for zero-overhead O(1) step
        self.conv_weight = nn.Parameter(torch.empty(self.d_inner, self.conv_kernel))
        self.conv_bias = nn.Parameter(torch.zeros(self.d_inner))
        nn.init.kaiming_uniform_(self.conv_weight, a=math.sqrt(5))

        # Selective state-space parameter projections (input-dependent dt, B, C)
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner, bias=True)
        nn.init.constant_(self.dt_proj.bias, -1.5)  # bias toward smooth temporal retention
        self.b_proj = nn.Linear(self.d_inner, self.d_state, bias=False)
        self.c_proj = nn.Linear(self.d_inner, self.d_state, bias=False)
        self.log_a = nn.Parameter(torch.linspace(-0.2, -2.5, self.d_state).unsqueeze(0).expand(self.d_inner, -1).clone())
        self.d_skip = nn.Parameter(torch.ones(self.d_inner))

        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> Mamba2LayerState:
        return Mamba2LayerState(
            conv_state=torch.zeros(batch_size, self.d_inner, self.conv_kernel - 1, device=device, dtype=dtype),
            ssm_state=torch.zeros(batch_size, self.d_inner, self.d_state, device=device, dtype=dtype),
        )

    def step(self, x: torch.Tensor, state: Mamba2LayerState) -> tuple[torch.Tensor, Mamba2LayerState]:
        """Single-step O(1) selective SSM transition.
        Args:
            x     : (B, d_model)
            state : Mamba2LayerState(conv_state=(B, d_inner, K-1), ssm_state=(B, d_inner, d_state))
        Returns:
            y          : (B, d_model)
            next_state : Mamba2LayerState
        """
        residual = x
        u_gate = self.in_proj(self.norm(x))                      # (B, 2 * d_inner)
        u, gate = u_gate.chunk(2, dim=-1)                        # (B, d_inner), (B, d_inner)

        # Causal depthwise conv update using ring window [conv_state, u]
        conv_window = torch.cat([state.conv_state, u.unsqueeze(-1)], dim=-1)  # (B, d_inner, K)
        next_conv_state = conv_window[:, :, 1:]                                # (B, d_inner, K-1)
        u_conv = (conv_window * self.conv_weight.unsqueeze(0)).sum(dim=-1) + self.conv_bias  # (B, d_inner)
        u_conv = F.silu(u_conv)

        # Selective discretization: dt in (0, 1), A_bar = exp(-dt * softplus(-log_a))
        dt = F.softplus(self.dt_proj(u_conv)).clamp(max=4.0)      # (B, d_inner)
        a_rate = F.softplus(-self.log_a)                          # (d_inner, d_state)
        a_bar = torch.exp(-dt.unsqueeze(-1) * a_rate.unsqueeze(0))  # (B, d_inner, d_state)

        b_t = self.b_proj(u_conv)                                 # (B, d_state)
        c_t = self.c_proj(u_conv)                                 # (B, d_state)

        # Exact O(1) recurrent SSM state update: h_t = A_bar * h_{t-1} + (dt * u) * B_t
        bu = (dt * u_conv).unsqueeze(-1) * b_t.unsqueeze(1)       # (B, d_inner, d_state)
        next_ssm_state = a_bar * state.ssm_state + bu             # (B, d_inner, d_state)

        # Output readout: y_ssm = <h_t, C_t> + D * u_conv
        y_ssm = (next_ssm_state * c_t.unsqueeze(1)).sum(dim=-1) + self.d_skip.unsqueeze(0) * u_conv
        y_gated = self.out_norm(y_ssm * F.silu(gate))
        y = residual + self.out_proj(y_gated)
        return y, Mamba2LayerState(conv_state=next_conv_state, ssm_state=next_ssm_state)


class Mamba2Dynamics(nn.Module):
    """Multi-layer Mamba-2/SSD latent dynamics model: z_{t+1} = d_phi(z_t, a_t, h_t)."""

    def __init__(
        self,
        latent_dim: int = 256,
        action_dim: int = 8,
        d_model: int = 384,
        d_state: int = 64,
        expand: int = 2,
        conv_kernel: int = 4,
        num_layers: int = 4,
        simnorm_dim: int = 8,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.d_model = int(d_model)
        self.num_layers = int(num_layers)

        self.in_embed = nn.Sequential(
            nn.Linear(latent_dim + action_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [
                Mamba2Block(
                    d_model=d_model,
                    d_state=d_state,
                    expand=expand,
                    conv_kernel=conv_kernel,
                )
                for _ in range(num_layers)
            ]
        )
        self.out_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, latent_dim),
        )
        self.simnorm = SimNorm(simnorm_dim)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> list[Mamba2LayerState]:
        return [blk.init_state(batch_size, device, dtype) for blk in self.blocks]

    def step(
        self,
        z_t: torch.Tensor,
        a_t: torch.Tensor,
        state: list[Mamba2LayerState] | None = None,
    ) -> tuple[torch.Tensor, list[Mamba2LayerState]]:
        """O(1) single-step latent prediction.
        Args:
            z_t   : (B, latent_dim)
            a_t   : (B, action_dim)
            state : list of Mamba2LayerState or None
        Returns:
            z_next     : (B, latent_dim)
            next_state : list of Mamba2LayerState
        """
        if state is None:
            state = self.init_state(z_t.shape[0], z_t.device, z_t.dtype)
        h = self.in_embed(torch.cat([z_t, a_t], dim=-1))  # (B, d_model)
        next_states: list[Mamba2LayerState] = []
        for blk, st in zip(self.blocks, state):
            h, nst = blk.step(h, st)
            next_states.append(nst)
        delta = self.out_head(h)  # (B, latent_dim)
        z_next = self.simnorm(z_t + delta)
        return z_next, next_states


class GRUDynamics(nn.Module):
    """Multi-layer GRU latent dynamics model with exact O(1) single-step `step()`."""

    def __init__(
        self,
        latent_dim: int = 256,
        action_dim: int = 8,
        d_model: int = 384,
        num_layers: int = 3,
        simnorm_dim: int = 8,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.d_model = int(d_model)
        self.num_layers = int(num_layers)

        self.in_embed = nn.Sequential(
            nn.Linear(latent_dim + action_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.cells = nn.ModuleList([nn.GRUCell(d_model, d_model) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        self.out_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, latent_dim),
        )
        self.simnorm = SimNorm(simnorm_dim)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> list[torch.Tensor]:
        return [torch.zeros(batch_size, self.d_model, device=device, dtype=dtype) for _ in range(self.num_layers)]

    def step(
        self,
        z_t: torch.Tensor,
        a_t: torch.Tensor,
        state: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if state is None:
            state = self.init_state(z_t.shape[0], z_t.device, z_t.dtype)
        h = self.in_embed(torch.cat([z_t, a_t], dim=-1))  # (B, d_model)
        next_states: list[torch.Tensor] = []
        for cell, norm, st in zip(self.cells, self.norms, state):
            h_new = cell(h, st)
            next_states.append(h_new)
            h = norm(h + h_new)
        z_next = self.simnorm(z_t + self.out_head(h))
        return z_next, next_states


class MLPDynamics(nn.Module):
    """Stateless TD-MPC2 residual MLP dynamics model (O(1) step baseline)."""

    def __init__(
        self,
        latent_dim: int = 256,
        action_dim: int = 8,
        d_model: int = 384,
        num_layers: int = 3,
        simnorm_dim: int = 8,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        layers: list[nn.Module] = [nn.Linear(latent_dim + action_dim, d_model), nn.LayerNorm(d_model), nn.Mish()]
        for _ in range(max(1, num_layers - 1)):
            layers.extend([nn.Linear(d_model, d_model), nn.LayerNorm(d_model), nn.Mish()])
        layers.append(nn.Linear(d_model, latent_dim))
        self.net = nn.Sequential(*layers)
        self.simnorm = SimNorm(simnorm_dim)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> None:
        return None

    def step(self, z_t: torch.Tensor, a_t: torch.Tensor, state: Any = None) -> tuple[torch.Tensor, None]:
        delta = self.net(torch.cat([z_t, a_t], dim=-1))
        return self.simnorm(z_t + delta), None


def build_dynamics(cfg: dict[str, Any]) -> nn.Module:
    dtype = str(cfg.get("dynamics_type", "mamba2")).lower()
    common = dict(
        latent_dim=int(cfg["latent_dim"]),
        action_dim=int(cfg["action_dim"]),
        d_model=int(cfg.get("dynamics_d_model", 384)),
        num_layers=int(cfg.get("dynamics_num_layers", 4)),
        simnorm_dim=int(cfg.get("simnorm_dim", 8)),
    )
    if dtype == "mamba2":
        return Mamba2Dynamics(
            **common,
            d_state=int(cfg.get("dynamics_d_state", 64)),
            expand=int(cfg.get("dynamics_expand", 2)),
            conv_kernel=int(cfg.get("dynamics_conv_kernel", 4)),
        )
    if dtype == "gru":
        return GRUDynamics(**common)
    if dtype == "mlp":
        return MLPDynamics(**common)
    raise ValueError(f"Unknown dynamics_type: {dtype}")
