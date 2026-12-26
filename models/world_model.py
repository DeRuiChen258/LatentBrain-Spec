"""Small-Scale Latent World Model Brain (5M ~ 30M parameters, TD-MPC2 / JEPA architecture).

Components:
  1. MultimodalEncoder    : Fuses frozen visual features v_t (DINOv2-small / ResNet-18 /
                            MobileNetV3) + proprioception s_t -> compact latent z_t in R^256
  2. EMA Target Encoder   : Momentum-updated copy of MultimodalEncoder with stop_gradient
                            to prevent representation collapse during multi-step training
  3. LanguageGoalProjector: Projects natural-language instruction embedding e_lang -> g_lang
                            with FiLM conditioning for goal-directed reward/value/prior heads
  4. Dynamics Model       : Mamba-2/SSM or GRU predicting z_{t+1} = d_phi(z_t, a_t, h_t)
                            with exact O(1) single-step recurrent state update
  5. Prediction Heads     : Goal-conditioned RewardHead, 3-member EnsembleValueHead (for
                            uncertainty-aware planning), and PolicyPriorHead (CEM warm-start)

Joint training loss (Prompt Stage 2):
    L = L_consistency + alpha * L_reward + beta * L_value + gamma_prior * L_prior
"""
from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dynamics import SimNorm, build_dynamics
from .vision_backbone import BACKBONE_DIMS, FrozenVisionBackbone


class MultimodalEncoder(nn.Module):
    """Encodes (vision_feat, proprio_obs) -> compact SimNorm latent z_t in R^{latent_dim}."""

    def __init__(
        self,
        vision_feat_dim: int = 384,
        proprio_dim: int = 72,
        hidden_dim: int = 384,
        latent_dim: int = 256,
        simnorm_dim: int = 8,
    ) -> None:
        super().__init__()
        self.vis_proj = nn.Sequential(
            nn.Linear(vision_feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
        )
        self.prop_proj = nn.Sequential(
            nn.Linear(proprio_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.Mish(),
            nn.Linear(hidden_dim // 2, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.Mish(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim // 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.simnorm = SimNorm(simnorm_dim)

    def forward(self, vision_feat: torch.Tensor, proprio_obs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            vision_feat : (..., D_v)
            proprio_obs : (..., D_s)
        Returns:
            z_t         : (..., latent_dim)
        """
        v = self.vis_proj(vision_feat)
        p = self.prop_proj(proprio_obs)
        z = self.fusion(torch.cat([v, p], dim=-1))
        return self.simnorm(z)


class LanguageGoalProjector(nn.Module):
    """Maps 512-D BGE natural-language embedding -> goal latent g_lang & FiLM modulation."""

    def __init__(self, goal_raw_dim: int = 512, latent_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(goal_raw_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        self.film = nn.Linear(latent_dim, 2 * latent_dim)

    def forward(self, goal_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            goal_emb : (..., goal_raw_dim)
        Returns:
            g_lang : (..., latent_dim)
            gamma  : (..., latent_dim) FiLM scale around 1.0
            beta   : (..., latent_dim) FiLM shift
        """
        g = self.net(goal_emb)
        scale, shift = self.film(g).chunk(2, dim=-1)
        return g, 1.0 + 0.25 * torch.tanh(scale), 0.25 * torch.tanh(shift)


class RewardHead(nn.Module):
    """Language-goal-conditioned instantaneous reward predictor r_hat(z_t, a_t, g_lang)."""

    def __init__(self, latent_dim: int = 256, action_dim: int = 8, hidden_dim: int = 384) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * latent_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.Mish(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, z_t: torch.Tensor, a_t: torch.Tensor, g_lang: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z_t, a_t, g_lang], dim=-1))  # (..., 1)


class EnsembleValueHead(nn.Module):
    """Ensemble state-value head V^(m)(z_t, g_lang) for low-bias terminal scoring in CEM/MPPI."""

    def __init__(
        self,
        latent_dim: int = 256,
        hidden_dim: int = 384,
        ensemble_size: int = 3,
    ) -> None:
        super().__init__()
        self.ensemble_size = int(ensemble_size)
        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(2 * latent_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.Mish(),
                    nn.Linear(hidden_dim, hidden_dim // 2),
                    nn.LayerNorm(hidden_dim // 2),
                    nn.Mish(),
                    nn.Linear(hidden_dim // 2, 1),
                )
                for _ in range(self.ensemble_size)
            ]
        )

    def forward_all(self, z_t: torch.Tensor, g_lang: torch.Tensor) -> torch.Tensor:
        """Returns (E, ..., 1) tensor of value predictions across ensemble members."""
        inp = torch.cat([z_t, g_lang], dim=-1)
        return torch.stack([head(inp) for head in self.heads], dim=0)

    def forward(self, z_t: torch.Tensor, g_lang: torch.Tensor, conservative: bool = True) -> torch.Tensor:
        vals = self.forward_all(z_t, g_lang)  # (E, ..., 1)
        if conservative:
            # Conservative mean - 0.5*std penalizes hallucinated high-uncertainty rollouts
            return vals.mean(dim=0) - 0.25 * vals.std(dim=0, unbiased=False)
        return vals.mean(dim=0)


class PolicyPriorHead(nn.Module):
    """Goal-conditioned stochastic action prior pi(a_t | z_t, g_lang) for CEM/MPPI warm-start."""

    def __init__(self, latent_dim: int = 256, action_dim: int = 8, hidden_dim: int = 384) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.Mish(),
        )
        self.mean_head = nn.Linear(hidden_dim // 2, action_dim)
        self.log_std_head = nn.Linear(hidden_dim // 2, action_dim)

    def forward(self, z_t: torch.Tensor, g_lang: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(torch.cat([z_t, g_lang], dim=-1))
        mean = torch.tanh(self.mean_head(h))  # (..., D_a) in [-1, 1]
        log_std = self.log_std_head(h).clamp(-3.0, 0.2)
        return mean, log_std


class WorldModelBrain(nn.Module):
    """Complete Small-Scale Latent World Model Brain (strictly 5M ~ 30M parameters).

    During offline feature-cached training, `attach_vision_backbone=False` keeps GPU
    VRAM < 1.5 GB on an 8 GB RTX 5070. During online inference, `attach_vision_backbone=True`
    attaches the frozen visual encoder so raw `(B, 3, 128, 128)` uint8 frames flow straight
    into latent planning.
    """

    def __init__(
        self,
        cfg: dict[str, Any],
        attach_vision_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.cfg = copy.deepcopy(cfg)
        self.vision_backbone_name = str(cfg.get("vision_backbone", "dinov2_small"))
        self.image_size = int(cfg.get("image_size", 128))
        self.vision_feat_dim = int(cfg.get("vision_feat_dim", BACKBONE_DIMS[self.vision_backbone_name]))
        self.proprio_dim = int(cfg["proprio_dim"])
        self.action_dim = int(cfg["action_dim"])
        self.goal_raw_dim = int(cfg.get("goal_raw_dim", 512))
        self.latent_dim = int(cfg.get("latent_dim", 256))
        self.hidden_dim = int(cfg.get("hidden_dim", 384))
        self.simnorm_dim = int(cfg.get("simnorm_dim", 8))
        self.ema_tau = float(cfg.get("ema_tau", 0.995))
        self.gamma = float(cfg.get("gamma", 0.98))

        self.vision_backbone: FrozenVisionBackbone | None = (
            FrozenVisionBackbone(self.vision_backbone_name, image_size=self.image_size)
            if attach_vision_backbone
            else None
        )

        # Online encoder & EMA target encoder (stop_gradient)
        self.encoder = MultimodalEncoder(
            vision_feat_dim=self.vision_feat_dim,
            proprio_dim=self.proprio_dim,
            hidden_dim=self.hidden_dim,
            latent_dim=self.latent_dim,
            simnorm_dim=self.simnorm_dim,
        )
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        self.goal_proj = LanguageGoalProjector(self.goal_raw_dim, self.latent_dim)
        self.dynamics = build_dynamics(cfg)
        self.reward_head = RewardHead(self.latent_dim, self.action_dim, self.hidden_dim)
        self.value_head = EnsembleValueHead(
            self.latent_dim, self.hidden_dim, ensemble_size=int(cfg.get("value_ensemble_size", 3))
        )
        self.target_value_head = copy.deepcopy(self.value_head)
        for p in self.target_value_head.parameters():
            p.requires_grad_(False)
        self.prior_head = PolicyPriorHead(self.latent_dim, self.action_dim, self.hidden_dim)

    def attach_vision(self, device: str | torch.device | None = None) -> None:
        if self.vision_backbone is None:
            self.vision_backbone = FrozenVisionBackbone(self.vision_backbone_name, image_size=self.image_size)
            if device is not None:
                self.vision_backbone.to(device)

    @torch.no_grad()
    def update_ema(self, tau: float | None = None) -> None:
        """Update EMA target encoder and target value head (with stop_gradient)."""
        m = self.ema_tau if tau is None else float(tau)
        for p_online, p_ema in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_ema.data.mul_(m).add_(p_online.data, alpha=1.0 - m)
        for p_online, p_ema in zip(self.value_head.parameters(), self.target_value_head.parameters()):
            p_ema.data.mul_(m).add_(p_online.data, alpha=1.0 - m)

    def encode_goal(self, goal_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.goal_proj(goal_emb)

    def encode_features(self, vision_feat: torch.Tensor, proprio_obs: torch.Tensor, use_target: bool = False) -> torch.Tensor:
        if use_target:
            with torch.no_grad():
                return self.target_encoder(vision_feat, proprio_obs)
        return self.encoder(vision_feat, proprio_obs)

    def encode_raw(self, rgb_obs: torch.Tensor, proprio_obs: torch.Tensor) -> torch.Tensor:
        """Online encoding from raw RGB (B, 3, H, W) + normalized proprio (B, D_s) -> z_t (B, D_z)."""
        if self.vision_backbone is None:
            raise RuntimeError("Vision backbone is not attached; call model.attach_vision(device) first.")
        v_feat = self.vision_backbone(rgb_obs)  # (B, D_v), no_grad frozen
        return self.encoder(v_feat, proprio_obs)

    def modulate_latent(self, z_t: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        return z_t * gamma + beta

    def imagine_step(
        self,
        z_t: torch.Tensor,
        a_t: torch.Tensor,
        g_lang: torch.Tensor,
        film_gamma: torch.Tensor,
        film_beta: torch.Tensor,
        dyn_state: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, Any]:
        """Single O(1) imagination step for GPU-parallel planning and K-step training rollouts.
        Returns (z_next, r_hat, next_dyn_state).
        """
        z_mod = self.modulate_latent(z_t, film_gamma, film_beta)
        r_hat = self.reward_head(z_mod, a_t, g_lang)                 # (B, 1)
        z_next, next_state = self.dynamics.step(z_t, a_t, dyn_state)  # (B, D_z)
        return z_next, r_hat, next_state

    def compute_loss(
        self,
        batch: dict[str, torch.Tensor],
        horizon: int = 10,
        rho: float = 0.85,
        alpha_reward: float = 2.0,
        beta_value: float = 1.0,
        gamma_prior: float = 0.5,
        consistency_type: str = "hybrid",
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Multi-step autoregressive latent rollout joint loss (Prompt Stage 2).

        Batch tensor shapes:
            vision_feat : (B, H_chunk, D_v)
            proprio_obs : (B, H_chunk, D_s)
            action      : (B, H_chunk - 1, D_a)
            reward      : (B, H_chunk - 1, 1)
            done        : (B, H_chunk - 1, 1)
            goal_emb    : (B, D_g)
        """
        v_seq = batch["vision_feat"]
        s_seq = batch["proprio_obs"]
        a_seq = batch["action"]
        r_seq = batch["reward"]
        d_seq = batch["done"]
        goal_emb = batch["goal_emb"]

        B, H_chunk, _ = v_seq.shape
        K = min(int(horizon), H_chunk - 1)

        g_lang, film_gamma, film_beta = self.encode_goal(goal_emb)  # (B, D_z)

        # Online initial latent z_0 (with gradients flowing into online encoder)
        z_pred = self.encode_features(v_seq[:, 0], s_seq[:, 0], use_target=False)  # (B, D_z)
        dyn_state = self.dynamics.init_state(B, z_pred.device, z_pred.dtype)

        # Precompute EMA target latents z^{target}_{0..K} under strict stop_gradient
        with torch.no_grad():
            z_targets = self.target_encoder(
                v_seq[:, : K + 1].reshape(B * (K + 1), -1),
                s_seq[:, : K + 1].reshape(B * (K + 1), -1),
            ).view(B, K + 1, self.latent_dim)

        loss_consistency = z_pred.new_tensor(0.0)
        loss_reward = z_pred.new_tensor(0.0)
        loss_value = z_pred.new_tensor(0.0)
        loss_prior = z_pred.new_tensor(0.0)
        cos_sim_sum = 0.0
        rew_mae_sum = 0.0
        weight_sum = 0.0

        # Active mask drops steps strictly after an episode terminal done=1
        alive = torch.ones((B, 1), device=z_pred.device, dtype=z_pred.dtype)

        for k in range(K):
            w_k = float(rho ** k)
            a_k = a_seq[:, k]      # (B, D_a)
            r_k = r_seq[:, k]      # (B, 1)
            d_k = d_seq[:, k]      # (B, 1)

            z_mod = self.modulate_latent(z_pred, film_gamma, film_beta)

            # 1. Reward prediction loss
            r_hat = self.reward_head(z_mod, a_k, g_lang)
            l_r = (F.smooth_l1_loss(r_hat, r_k, reduction="none") * alive).mean()
            loss_reward = loss_reward + w_k * l_r

            # 2. Value prediction loss against 1-step TD target with EMA target value head
            with torch.no_grad():
                z_next_tgt = z_targets[:, k + 1]
                z_next_tgt_mod = self.modulate_latent(z_next_tgt, film_gamma, film_beta)
                v_next_tgt = self.target_value_head(z_next_tgt_mod, g_lang, conservative=False)
                td_target = r_k + self.gamma * (1.0 - d_k) * v_next_tgt  # (B, 1)

            v_preds = self.value_head.forward_all(z_mod, g_lang)  # (E, B, 1)
            l_v = sum((F.smooth_l1_loss(vp, td_target, reduction="none") * alive).mean() for vp in v_preds) / len(v_preds)
            loss_value = loss_value + w_k * l_v

            # 3. Policy prior loss (advantage/return-weighted so prior learns crisp steering
            #    & skill trigger timing on positive trajectories while rejecting failure actions)
            if k < 6:
                p_mean, p_log_std = self.prior_head(z_mod.detach(), g_lang)
                with torch.no_grad():
                    # Strong filtering: train prior strongly on successful positive-value transitions,
                    # zero weight on negative collision/fall trajectories!
                    good_w = torch.sigmoid(4.0 * (td_target - 0.15)) * (r_k > -0.8).float() * alive
                nll = 0.5 * (((a_k - p_mean) / p_log_std.exp()) ** 2 + 2.0 * p_log_std).mean(dim=-1, keepdim=True)
                mse_prior = F.smooth_l1_loss(p_mean, a_k, reduction="none").mean(dim=-1, keepdim=True)
                loss_prior = loss_prior + w_k * ((mse_prior + 0.02 * nll) * good_w).mean()

            # 4. Autoregressive dynamics transition z_k -> z_{k+1}
            z_next_pred, dyn_state = self.dynamics.step(z_pred, a_k, dyn_state)
            z_next_target = z_targets[:, k + 1].detach()  # explicit stop_gradient

            # 5. Consistency loss (Cosine + Smooth-L1 hybrid against EMA target)
            cos = F.cosine_similarity(z_next_pred, z_next_target, dim=-1).unsqueeze(-1)  # (B, 1)
            l_cos = ((1.0 - cos) * alive).mean()
            l_l1 = (F.smooth_l1_loss(z_next_pred, z_next_target, reduction="none").mean(dim=-1, keepdim=True) * alive).mean()
            if consistency_type == "cosine":
                l_c = l_cos
            elif consistency_type == "smooth_l1":
                l_c = l_l1
            else:
                l_c = l_cos + 2.0 * l_l1
            loss_consistency = loss_consistency + w_k * l_c

            with torch.no_grad():
                cos_sim_sum += float(cos.mean().item())
                rew_mae_sum += float((r_hat - r_k).abs().mean().item())
            weight_sum += w_k

            z_pred = z_next_pred
            alive = alive * (1.0 - d_k)

        loss_consistency = loss_consistency / max(1e-6, weight_sum)
        loss_reward = loss_reward / max(1e-6, weight_sum)
        loss_value = loss_value / max(1e-6, weight_sum)
        loss_prior = loss_prior / max(1e-6, min(6, K))

        total_loss = (
            loss_consistency
            + float(alpha_reward) * loss_reward
            + float(beta_value) * loss_value
            + float(gamma_prior) * loss_prior
        )
        metrics = {
            "loss_total": float(total_loss.detach().item()),
            "loss_consistency": float(loss_consistency.detach().item()),
            "loss_reward": float(loss_reward.detach().item()),
            "loss_value": float(loss_value.detach().item()),
            "loss_prior": float(loss_prior.detach().item()),
            "rollout_cos_sim": cos_sim_sum / max(1, K),
            "reward_mae": rew_mae_sum / max(1, K),
        }
        return total_loss, metrics

    def parameter_summary(self) -> dict[str, Any]:
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        ema_frozen = sum(p.numel() for p in self.target_encoder.parameters()) + sum(
            p.numel() for p in self.target_value_head.parameters()
        )
        if self.vision_backbone is not None:
            vision_frozen = self.vision_backbone.parameter_count()
        else:
            # Known exact frozen parameter counts of supported backbones
            vision_frozen = {"dinov2_small": 22_056_576, "resnet18": 11_176_512, "mobilenet_v3_small": 1_517_856}.get(
                self.vision_backbone_name, 0
            )
        total_inference = trainable + vision_frozen
        return {
            "trainable_core_params": int(trainable),
            "trainable_core_M": round(trainable / 1e6, 3),
            "ema_shadow_params": int(ema_frozen),
            "vision_backbone": self.vision_backbone_name,
            "vision_backbone_frozen_params": int(vision_frozen),
            "vision_backbone_M": round(vision_frozen / 1e6, 3),
            "total_inference_params": int(total_inference),
            "total_inference_M": round(total_inference / 1e6, 3),
            "within_5M_to_30M_budget": bool(5_000_000 <= total_inference <= 30_000_000 and 5_000_000 <= trainable <= 30_000_000),
        }
