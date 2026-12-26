"""Stage 3 Fully GPU-Parallelized Latent-Space CEM / MPPI Online Planner.

Strict compliance with Prompt Section III Stage 3:
  - Parallel GPU batch sampling of N = 256..512 candidate action sequences of horizon H = 5..15
  - Zero Python inner loops over candidates: all N trajectories advance simultaneously
    in one batched tensor graph using O(1) dynamics `step(z_t, a_t, h_t)`
  - Full `torch.amp.autocast('cuda', dtype=torch.bfloat16)` acceleration
  - Supports both CEM (elite Gaussian refit) and MPPI (softmax temperature weighting)
  - Warm-starts from PolicyPriorHead + shifted previous optimal action plan
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from models.world_model import WorldModelBrain


@dataclass
class PlanResult:
    action: np.ndarray          # (D_a,) float32 first action to execute
    plan_seq: np.ndarray        # (H, D_a) float32 optimal planned sequence
    predicted_return: float     # expected discounted latent return of best trajectory
    predicted_step_reward: float
    predicted_value: float
    planning_ms: float
    method: str


class LatentMPCPlanner:
    """Vectorized GPU-parallel CEM / MPPI planner operating purely in latent space."""

    def __init__(
        self,
        model: WorldModelBrain,
        method: str = "cem",
        horizon: int = 10,
        num_samples: int = 384,
        num_elites: int = 48,
        num_iterations: int = 5,
        num_prior_samples: int = 48,
        momentum: float = 0.1,
        min_std: float = 0.05,
        max_std: float = 0.80,
        temperature: float = 0.5,
        gamma: float = 0.98,
        prior_reg: float = 2.8,
        smooth_reg: float = 0.15,
        use_bf16: bool = True,
        action_low: float = -1.0,
        action_high: float = 1.0,
    ) -> None:
        if method not in ("cem", "mppi"):
            raise ValueError(f"Unsupported planner method: {method}")
        self.model = model
        self.method = method
        self.horizon = int(horizon)
        self.num_samples = int(num_samples)
        self.num_elites = min(int(num_elites), self.num_samples)
        self.num_iterations = int(num_iterations)
        self.num_prior_samples = min(int(num_prior_samples), self.num_samples // 2)
        self.momentum = float(momentum)
        self.min_std = float(min_std)
        self.max_std = float(max_std)
        self.temperature = float(temperature)
        self.gamma = float(gamma)
        self.prior_reg = float(prior_reg)
        self.smooth_reg = float(smooth_reg)
        self.use_bf16 = bool(use_bf16)
        self.action_low = float(action_low)
        self.action_high = float(action_high)

        self._prev_mean: torch.Tensor | None = None
        self._use_cuda_graph: bool = True
        self._eval_graphs: dict[tuple[int, int, int, torch.dtype], tuple[Any, ...]] = {}

    def reset(self) -> None:
        self._prev_mean = None

    @torch.no_grad()
    def _evaluate_batch_fast(
        self,
        z0: torch.Tensor,
        actions: torch.Tensor,
        g_lang: torch.Tensor,
        film_gamma: torch.Tensor,
        film_beta: torch.Tensor,
        *,
        allow_cuda_graph: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Execute `_evaluate_batch` via keyed CUDA Graph replay on CUDA (zero Python loop / GIL overhead!)."""
        if not (allow_cuda_graph and self._use_cuda_graph and z0.is_cuda and not torch.cuda.is_current_stream_capturing()):
            return self._evaluate_batch(z0, actions, g_lang, film_gamma, film_beta)

        N, H, D_a = actions.shape
        key = (N, H, D_a, actions.dtype)
        entry = self._eval_graphs.get(key)
        if entry is None:
            try:
                s_z0 = z0.detach().clone()
                s_act = actions.detach().clone()
                s_g = g_lang.detach().clone()
                s_fg = film_gamma.detach().clone()
                s_fb = film_beta.detach().clone()
                side = torch.cuda.Stream(device=z0.device)
                side.wait_stream(torch.cuda.current_stream(device=z0.device))
                with torch.cuda.stream(side):
                    for _ in range(3):
                        self._evaluate_batch(s_z0, s_act, s_g, s_fg, s_fb)
                torch.cuda.current_stream(device=z0.device).wait_stream(side)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=side):
                    o_ret, o_r0, o_v = self._evaluate_batch(s_z0, s_act, s_g, s_fg, s_fb)
                entry = (graph, s_z0, s_act, s_g, s_fg, s_fb, o_ret, o_r0, o_v)
                self._eval_graphs[key] = entry
            except Exception:
                self._use_cuda_graph = False
                return self._evaluate_batch(z0, actions, g_lang, film_gamma, film_beta)

        graph, s_z0, s_act, s_g, s_fg, s_fb, o_ret, o_r0, o_v = entry
        s_z0.copy_(z0)
        s_act.copy_(actions)
        s_g.copy_(g_lang)
        s_fg.copy_(film_gamma)
        s_fb.copy_(film_beta)
        graph.replay()
        return o_ret, o_r0, o_v

    @torch.no_grad()
    def _rollout_prior_candidates(
        self,
        z0: torch.Tensor,          # (1, D_z)
        g_lang: torch.Tensor,      # (1, D_z)
        film_gamma: torch.Tensor,  # (1, D_z)
        film_beta: torch.Tensor,   # (1, D_z)
        n_prior: int,
    ) -> torch.Tensor:
        """Generate n_prior warm-start action sequences (n_prior, H, D_a) using PolicyPriorHead."""
        z = z0.expand(n_prior, -1)
        g = g_lang.expand(n_prior, -1)
        fg = film_gamma.expand(n_prior, -1)
        fb = film_beta.expand(n_prior, -1)
        dyn_state = self.model.dynamics.init_state(n_prior, z.device, z.dtype)

        actions_list: list[torch.Tensor] = []
        for h in range(self.horizon):
            z_mod = self.model.modulate_latent(z, fg, fb)
            mean, log_std = self.model.prior_head(z_mod, g)  # (n_prior, D_a)
            # First candidate is deterministic mean; remaining sample around prior
            noise = torch.randn_like(mean) * log_std.exp() * 0.35
            noise[0] = 0.0
            a_h = (mean + noise).clamp(self.action_low, self.action_high)
            actions_list.append(a_h)
            z, dyn_state = self.model.dynamics.step(z, a_h, dyn_state)
        return torch.stack(actions_list, dim=1)  # (n_prior, H, D_a)

    @torch.no_grad()
    def _evaluate_batch(
        self,
        z0: torch.Tensor,          # (1, D_z)
        actions: torch.Tensor,     # (N, H, D_a)
        g_lang: torch.Tensor,      # (1, D_z)
        film_gamma: torch.Tensor,  # (1, D_z)
        film_beta: torch.Tensor,   # (1, D_z)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Batch-rollout all N candidate sequences in parallel on GPU.

        Returns:
            returns      : (N,) discounted cumulative return sum_{h=0}^{H-1} gamma^h r_h + gamma^H V(z_H)
            first_reward : (N,) immediate step-0 predicted reward
            term_value   : (N,) terminal value estimate
        """
        N, H, _ = actions.shape
        z = z0.expand(N, -1)
        g = g_lang.expand(N, -1)
        fg = film_gamma.expand(N, -1)
        fb = film_beta.expand(N, -1)
        dyn_state = self.model.dynamics.init_state(N, z.device, z.dtype)

        total_return = torch.zeros(N, device=z.device, dtype=torch.float32)
        first_reward = torch.zeros(N, device=z.device, dtype=torch.float32)
        discount = 1.0

        for h in range(H):
            a_h = actions[:, h, :]  # (N, D_a)
            if self.prior_reg > 0.0:
                z_mod_h = self.model.modulate_latent(z, fg, fb)
                p_mu_h, _ = self.model.prior_head(z_mod_h, g)  # (N, D_a)
                # Offline MBRL trust-region penalty prevents OOD reward-hacking
                kl_pen = (a_h - p_mu_h.float()).pow(2).sum(dim=-1)
            else:
                kl_pen = 0.0
            z, r_h, dyn_state = self.model.imagine_step(z, a_h, g, fg, fb, dyn_state)
            r_flat = r_h.squeeze(-1).float()  # (N,)
            if h == 0:
                first_reward = r_flat
            total_return = total_return + discount * (r_flat - self.prior_reg * kl_pen)
            discount *= self.gamma

        z_term_mod = self.model.modulate_latent(z, fg, fb)
        v_term = self.model.value_head(z_term_mod, g, conservative=True).squeeze(-1).float()  # (N,)
        total_return = total_return + discount * v_term
        # Mild temporal action-smoothness regularization prevents jerky yaw/trigger spikes
        if H > 1 and self.smooth_reg > 0.0:
            smooth_pen = (actions[:, 1:, :] - actions[:, :-1, :]).pow(2).mean(dim=(1, 2))
            total_return = total_return - self.smooth_reg * smooth_pen
        return total_return, first_reward, v_term

    @torch.no_grad()
    def plan(
        self,
        z0: torch.Tensor,        # (1, D_z) or (D_z,)
        goal_emb: torch.Tensor,  # (1, D_g) or (D_g,)
        warm_start: bool = True,
    ) -> PlanResult:
        """Compute optimal latent-space action sequence via parallel CEM or MPPI."""
        t0 = time.perf_counter()
        if z0.ndim == 1:
            z0 = z0.unsqueeze(0)
        if goal_emb.ndim == 1:
            goal_emb = goal_emb.unsqueeze(0)

        device = z0.device
        param_dtype = next(self.model.parameters()).dtype
        # Native fp16/bf16 weights bypass autocast dispatch overhead completely!
        native_lowp = param_dtype in (torch.float16, torch.bfloat16)
        amp_enabled = (not native_lowp) and self.use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
        in_dtype = param_dtype if native_lowp else torch.float32
        z0 = z0.to(dtype=in_dtype)
        goal_emb = goal_emb.to(dtype=in_dtype)
        D_a = self.model.action_dim
        H = self.horizon
        N = self.num_samples

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            g_lang, fg, fb = self.model.encode_goal(goal_emb)

            # Initialize Gaussian sampling distribution (H, D_a)
            if warm_start and self._prev_mean is not None and self._prev_mean.shape == (H, D_a):
                mean = torch.cat([self._prev_mean[1:], self._prev_mean[-1:]], dim=0).to(device=device, dtype=torch.float32)
                std = torch.full((H, D_a), 0.35, device=device, dtype=torch.float32)
            else:
                mean = torch.zeros((H, D_a), device=device, dtype=torch.float32)
                std = torch.full((H, D_a), self.max_std, device=device, dtype=torch.float32)

            prior_cands: torch.Tensor | None = None
            if self.num_prior_samples > 0:
                prior_cands = self._rollout_prior_candidates(z0, g_lang, fg, fb, self.num_prior_samples).float()
                if warm_start and self._prev_mean is not None and self._prev_mean.shape == (H, D_a):
                    mean = 0.65 * prior_cands[0] + 0.35 * mean
                else:
                    mean = prior_cands[0].clone()
                std = torch.full((H, D_a), 0.28, device=device, dtype=torch.float32)
                if D_a >= 8:
                    std[:, 4:8] = 0.12

            n_gauss = N - (self.num_prior_samples if prior_cands is not None else 0)
            best_ret_t = torch.tensor(-1e9, device=device, dtype=torch.float32)
            best_r0_t = torch.tensor(0.0, device=device, dtype=torch.float32)
            best_v_t = torch.tensor(0.0, device=device, dtype=torch.float32)

            for it in range(self.num_iterations):
                eps = torch.randn((n_gauss, H, D_a), device=device, dtype=torch.float32)
                gauss_cands = (mean.unsqueeze(0) + std.unsqueeze(0) * eps).clamp(self.action_low, self.action_high)
                gauss_cands[0] = mean.clamp(self.action_low, self.action_high)

                if prior_cands is not None and it == 0:
                    cands = torch.cat([prior_cands, gauss_cands], dim=0)
                else:
                    if prior_cands is not None:
                        gauss_cands[1] = prior_cands[0]
                    cands = gauss_cands

                returns, r0_all, v_all = self._evaluate_batch_fast(
                    z0, cands.to(dtype=in_dtype), g_lang, fg, fb, allow_cuda_graph=not amp_enabled
                )

                # Pure-GPU best tracking (zero host-device .item() stalls inside loop!)
                max_val, max_idx = torch.max(returns, dim=0)
                better = max_val > best_ret_t
                best_ret_t = torch.where(better, max_val, best_ret_t)
                best_r0_t = torch.where(better, r0_all[max_idx], best_r0_t)
                best_v_t = torch.where(better, v_all[max_idx], best_v_t)

                # Distribution update (CEM vs MPPI)
                if self.method == "cem":
                    k = min(self.num_elites, cands.shape[0])
                    elite_vals, elite_idx = torch.topk(returns, k=k, dim=0)
                    elites = cands[elite_idx]  # (k, H, D_a)
                    weights = torch.softmax((elite_vals - elite_vals.max()) / max(1e-3, self.temperature), dim=0)
                    w = weights.view(k, 1, 1)
                    new_mean = (w * elites).sum(dim=0)
                    new_var = (w * (elites - new_mean.unsqueeze(0)) ** 2).sum(dim=0)
                    new_std = torch.sqrt(new_var + 1e-6).clamp(self.min_std, self.max_std)
                else:  # MPPI importance weighting across full batch
                    weights = torch.softmax((returns - returns.max()) / max(1e-3, self.temperature), dim=0)
                    w = weights.view(-1, 1, 1)
                    new_mean = (w * cands).sum(dim=0)
                    new_var = (w * (cands - new_mean.unsqueeze(0)) ** 2).sum(dim=0)
                    new_std = torch.sqrt(new_var + 1e-6).clamp(self.min_std, self.max_std)

                mean = self.momentum * mean + (1.0 - self.momentum) * new_mean
                std = self.momentum * std + (1.0 - self.momentum) * new_std

            # Final action uses blended distribution mean (smooth) with warm-start cache
            final_seq = mean.clamp(self.action_low, self.action_high)
            self._prev_mean = final_seq.detach().clone()
            scalars = torch.stack([best_ret_t, best_r0_t, best_v_t]).cpu().tolist()

        dt_ms = (time.perf_counter() - t0) * 1000.0
        plan_np = final_seq.detach().cpu().numpy().astype(np.float32)
        return PlanResult(
            action=plan_np[0].copy(),
            plan_seq=plan_np,
            predicted_return=float(scalars[0]),
            predicted_step_reward=float(scalars[1]),
            predicted_value=float(scalars[2]),
            planning_ms=dt_ms,
            method=self.method,
        )


@torch.no_grad()
def benchmark_planner(
    planner: LatentMPCPlanner,
    device: torch.device,
    warmup: int = 10,
    iters: int = 50,
) -> dict[str, Any]:
    """Measure steady-state P50/P95/P99 latency (ms), achievable Hz, and peak VRAM (MB)."""
    z0 = torch.randn(1, planner.model.latent_dim, device=device)
    g0 = torch.randn(1, planner.model.goal_raw_dim, device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for _ in range(warmup):
        planner.plan(z0, g0, warm_start=True)
    times: list[float] = []
    for _ in range(iters):
        res = planner.plan(z0, g0, warm_start=True)
        times.append(res.planning_ms)
    arr = np.asarray(times, dtype=np.float64)
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
    return {
        "method": planner.method,
        "num_samples": planner.num_samples,
        "horizon": planner.horizon,
        "num_iterations": planner.num_iterations,
        "bf16": planner.use_bf16,
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "mean_hz": round(1000.0 / max(1e-3, float(np.mean(arr))), 1),
        "peak_vram_mb": round(peak_mb, 1),
    }
