<div align="center">

# LatentBrain-Spec · Unitree G1 Sub-30M Latent World Model Brain

**Natural-Language Driven Autonomous Embodied Decision-Making on 53-DoF Unitree G1 + Inspire FTP 5-Finger Dexterous Hands (Isaac Lab 3 / Newton)**

**面向 53-DoF 宇树 Unitree G1（Inspire FTP 五指灵巧手）的小参数潜空间世界模型大脑与全要素物理闭环系统**

![Isaac Lab 3](https://img.shields.io/badge/Simulator-Isaac%20Lab%203%20%2F%20Newton-0ea5e9)
![DOF](https://img.shields.io/badge/Robot-Unitree%20G1%2053--DoF%20Inspire%20FTP-6366f1)
![Params](https://img.shields.io/badge/World%20Model-27.7M%20Total%20%7C%205.7M%20Core-10b981)
![Planner](https://img.shields.io/badge/FP16%20CUDAGraph-7.47ms%20%28133Hz%29-f59e0b)
![VRAM](https://img.shields.io/badge/GPU-RTX%205070%208GB-8b5cf6)
![Tests](https://img.shields.io/badge/pytest-20%2F20%20passed-22c55e)
![License](https://img.shields.io/badge/License-MIT%20%2B%20No%20Claude-ef4444)

[**English**](#-english) · [**简体中文**](#-简体中文) · [**GIF Showcase (24 Demos)**](#-video-showcase--全部录像-gif-展示) · [**Algorithms / 算法原理**](#-architecture--algorithms--架构与核心算法) · [**Benchmarks / 实验数据**](#-benchmarks--figures--实验评估与图表) · [**Quick Start / 快速上手**](#-quick-start--快速上手)

</div>

> **Safety & Scope Notice / 安全与范围声明**：All training, evaluation, and closed-loop demonstrations in this repository run strictly inside **local Isaac Lab 3 (`Newton / MJWarp`) physics simulation** (with historical MuJoCo comparison baselines). No physical Unitree G1 hardware or real DDS motor commands are connected. / 本项目全部训练、评估与端到端闭环验证均在本地 **Isaac Lab 3（Newton / MJWarp）** 物理仿真环境中完成，未连接实体 Unitree G1 或下发实机 DDS 指令。

---

## World Overview / 全要素可组合综合场景

<p align="center">
  <img src="docs/media/figures/arena_panoramic.png" width="96%" alt="Isaac Lab 3 Comprehensive Arena Panoramic Overview"/>
</p>

<table width="100%">
  <tr>
    <td width="50%" align="center">
      <img src="docs/media/figures/arena_spawn_hub.png" width="100%" alt="Zone A Spawn Hub"/>
      <br/><sub><b>Zone A · Plaza Spawn Hub</b> — Clean 1 m concrete grid, framed takeoff pad & HSV-safe landmarks<br/>平地出生广场与无色域冲突参照指引</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/media/figures/arena_center_room.png" width="100%" alt="Zone B+C Doorway Room and Hollow Red Cup"/>
      <br/><sub><b>Zone B+C · Doorway Room & Cup Table</b> — Zebra alignment stripes, cantilevered table & 24-segment hollow red cup<br/>蓝色门洞斑马线、剖切房间与 24 段空心动态红杯</sub>
    </td>
  </tr>
</table>

All four zones coexist inside **one persistent USD arena** (Zone A flat plaza, Zone B+C central hurdle → blue doorway → room → table & cup, Zone D north wing 3-pillar slalom → 8-step stairs, Zone E south wing 9° slope / random rough / red curb / irregular blocks / 3-pillar bypass) so arbitrary multi-stage instructions execute continuously with **zero teleports** and **zero resets back to spawn** between consecutive commands.

四大功能区共存于**同一常驻 USD 综合场景**，支持任意跨区域连续行走与多任务复合执行，**全程零闪现、指令之间保持当前实时位姿衔接**。

---

## 🎬 Video Showcase / 全部录像 GIF 展示

All **24 curated recordings** converted to palette-optimized GIFs (speed-adjusted for brisk web playback; original 1280×720 / 960×540 HUD & 1st-person torso RGB inset preserved). / 全部 **24 段验收录像** 均已转为优化调色板 GIF（保留第三视角 HUD 与第一视角 RGB 侧窗）。

### A. Live-Pose Continuous Chain & Stairs Preview · 实时位姿连续接力与楼梯预览（1280×720 HD, `live_pose_transitions_v4`, **7/7 = 100%**）

Commands `01 → 02 → 03 → 04 → 05` run sequentially with **`reset_to_spawn=False`** (each starts at the exact `idle_pos` left by the previous command — **0 resets, 0 falls, 0 idle falls, 0 collisions**).

<table width="100%">
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="docs/media/gifs/live_01_pillar_then_stairs.gif" width="100%"/>
      <br/><b>01 · Pillar Slalom → Stairs (Up & Down)</b>
      <br/><sub>「先绕过前面的柱子，再上下楼梯」<br/><code>[-2.78, 0.00] → [10.45, 4.83, 0.77]</code> · <code>coll=0</code> · <code>idle_fell=False</code></sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="docs/media/gifs/live_02_wave_at_stairs_end.gif" width="100%"/>
      <br/><b>02 · Wave Right at Stairs Exit (No Reset)</b>
      <br/><sub>「原地站稳并挥手打招呼」<br/><code>[10.45, 4.83] → [10.46, 4.84, 0.77]</code> · <code>5-finger open palm</code></sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="docs/media/gifs/live_03_jump_at_stairs_end.gif" width="100%"/>
      <br/><b>03 · Rear-Clearance Step + Vertical Jump</b>
      <br/><sub>「原地屈膝跳一下」（自动避开身后楼梯边缘）<br/><code>[10.46, 4.84] → [10.98, 4.88]</code> · <code>air=0.425s, feet=0.197m</code></sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="docs/media/gifs/live_04_enter_room_from_north.gif" width="100%"/>
      <br/><b>04 · North Outer Aisle → Enter Room</b>
      <br/><sub>「穿过门口进入前面的房间」（北外道绕柱穿门）<br/><code>[10.98, 4.88] → [6.06, 0.20, 0.73]</code> · <code>coll=0</code></sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="docs/media/gifs/live_05_pick_cup_from_room.gif" width="100%"/>
      <br/><b>05 · Real 5-Finger Cup Grasp (In-Room Live)</b>
      <br/><sub>「帮我拿起桌子上的红色水杯」（真实五指包夹+左手托底）<br/><code>[6.06, 0.20] → lift=0.1565m</code> · <code>BASE_SUPPORT (1.54N)</code></sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="docs/media/gifs/live_06_preview_stairs_s202688.gif" width="100%"/>
      <br/><b>06a · Direct Stairs Preview (seed=202688)</b>
      <br/><sub>「上下楼梯」（起跑区直启，<code>com_height_m=0.65</code>）<br/><code>max_z=1.245m</code> · <code>tilt≤0.03rad</code> · <code>idle_fell=False</code></sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="docs/media/gifs/live_06_preview_stairs_s42863.gif" width="100%"/>
      <br/><b>06b · Direct Stairs Preview (seed=42863)</b>
      <br/><sub>「上下楼梯」（起跑区直启复现）<br/><code>max_z=1.246m</code> · <code>WM P50=41.0ms</code> · <code>idle_fell=False</code></sub>
    </td>
    <td width="50%" align="center" valign="middle">
      <sub><b>All 7/7 live-pose & stairs transitions passed</b><br/>Double-support descent completion gate + <code>com_height_m=0.65</code> knee anti-hyperextension tuning + zero-teleport orthogonal escape routes.<br/><br/>全部 <b>7/7</b> 零摔倒、零收尾摔倒、零碰撞通过。</sub>
    </td>
  </tr>
</table>

### B. HD Clarity, Guides & Zero-Teleport Long-Horizon Runs · 高清指引与全零闪现长链路（1280×720 HD, `clarity_guides_v2`, **3/3 = 100%**）

<table width="100%">
  <tr>
    <td width="33.3%" align="center" valign="top">
      <img src="docs/media/gifs/hd_07_cup_from_spawn.gif" width="100%"/>
      <br/><b>07 · Spawn → Bypass Hurdle → Room → Cup</b>
      <br/><sub><code>s202655</code> · <code>lift=0.1274m</code> · <code>hold=15.59s</code> · <code>coll=0</code></sub>
    </td>
    <td width="33.3%" align="center" valign="top">
      <img src="docs/media/gifs/hd_08_hurdle_room_cup_s202655.gif" width="100%"/>
      <br/><b>08a · Hurdle → Room → Cup (s202655)</b>
      <br/><sub><code>[T,T,T]</code> · <code>lift=0.1593m</code> · <code>L=22.6N</code> · <code>WM=44.8ms</code></sub>
    </td>
    <td width="33.3%" align="center" valign="top">
      <img src="docs/media/gifs/hd_08_hurdle_room_cup_s28196.gif" width="100%"/>
      <br/><b>08b · Hurdle → Room → Cup (s28196)</b>
      <br/><sub><code>[T,T,T]</code> · <code>lift=0.1572m</code> · <code>L=5.4N</code> · <code>WM=45.4ms</code></sub>
    </td>
  </tr>
</table>

### C. Comprehensive 14-Task Dual-Mode Audit · 14 类双模式随机指令全量验收（`audit_seed202620`, **14/14 = 100%**）

<table width="100%">
  <tr>
    <td width="33.3%" align="center" valign="top">
      <img src="docs/media/gifs/audit_01_enter_room.gif" width="100%"/>
      <br/><b>01 · Case 1: Enter Room</b>
      <br/><sub>「从蓝门走进前面的屋子里」 · <code>6.0s</code></sub>
    </td>
    <td width="33.3%" align="center" valign="top">
      <img src="docs/media/gifs/audit_02_complex_rough.gif" width="100%"/>
      <br/><b>02 · Case 2: Complex Rough + Pillars</b>
      <br/><sub>「在斜坡和凹凸不平的复杂地形上走过去绕过柱子」 · <code>12.4s</code></sub>
    </td>
    <td width="33.3%" align="center" valign="top">
      <img src="docs/media/gifs/audit_03_hurdle_room.gif" width="100%"/>
      <br/><b>03 · Case 2: Hurdle → Enter Room</b>
      <br/><sub>「先跳过前面的栏杆障碍，再穿过门口进入房间」 · <code>22.3s</code></sub>
    </td>
  </tr>
  <tr>
    <td width="33.3%" align="center" valign="top">
      <img src="docs/media/gifs/audit_04_walk_turn_wave.gif" width="100%"/>
      <br/><b>04 · Case 2: Walk → Turn → Wave</b>
      <br/><sub>「先往前走两米，再向左转六十度，最后挥手打招呼」 · <code>10.7s</code></sub>
    </td>
    <td width="33.3%" align="center" valign="top">
      <img src="docs/media/gifs/audit_05_pick_cup.gif" width="100%"/>
      <br/><b>05 · Case 1: Pick Up Red Cup</b>
      <br/><sub><i>"Pick up the red cup on the table"</i> · <code>6.3s</code></sub>
    </td>
    <td width="33.3%" align="center" valign="top">
      <img src="docs/media/gifs/audit_06_avoid_obstacle.gif" width="100%"/>
      <br/><b>06 · Case 1: Avoid Pillars</b>
      <br/><sub>「绕过前面的柱子到达绿色目标点」 · <code>8.5s</code></sub>
    </td>
  </tr>
  <tr>
    <td width="33.3%" align="center" valign="top">
      <img src="docs/media/gifs/audit_07_room_cup.gif" width="100%"/>
      <br/><b>07 · Case 2: Enter Room → Pick Cup</b>
      <br/><sub><i>"Enter the room and pick up the red cup"</i> · <code>11.2s</code></sub>
    </td>
    <td width="33.3%" align="center" valign="top">
      <img src="docs/media/gifs/audit_08_wave.gif" width="100%"/>
      <br/><b>08 · Case 1: Stop & Wave</b>
      <br/><sub>「停下来用右手挥挥手致意」 · <code>4.8s</code></sub>
    </td>
    <td width="33.3%" align="center" valign="top">
      <img src="docs/media/gifs/audit_09_parallel_walk_wave.gif" width="100%"/>
      <br/><b>09 · Case 2: Walk While Waving</b>
      <br/><sub><i>"Walk forward while waving hello"</i> · <code>5.2s</code></sub>
    </td>
  </tr>
  <tr>
    <td width="33.3%" align="center" valign="top">
      <img src="docs/media/gifs/audit_10_hurdle_room_cup.gif" width="100%"/>
      <br/><b>10 · Case 2: Hurdle → Room → Cup</b>
      <br/><sub><i>"Jump over the hurdle, enter room, pick cup"</i> · <code>28.9s</code></sub>
    </td>
    <td width="33.3%" align="center" valign="top">
      <img src="docs/media/gifs/audit_11_jump_vertical.gif" width="100%"/>
      <br/><b>11 · Case 1: Vertical Jump</b>
      <br/><sub>「在平地上向上跳起来」 · <code>2.1s</code></sub>
    </td>
    <td width="33.3%" align="center" valign="top">
      <img src="docs/media/gifs/audit_12_stairs.gif" width="100%"/>
      <br/><b>12 · Case 1: Stairs (Up & Down)</b>
      <br/><sub>「上下楼梯」 · <code>17.7s</code></sub>
    </td>
  </tr>
  <tr>
    <td width="33.3%" align="center" valign="top">
      <img src="docs/media/gifs/audit_13_jump_obstacle.gif" width="100%"/>
      <br/><b>13 · Case 1: Jump Over Hurdle</b>
      <br/><sub>「跳过前面的橙色栏杆障碍」 · <code>17.0s</code></sub>
    </td>
    <td width="33.3%" align="center" valign="top">
      <img src="docs/media/gifs/audit_14_turn.gif" width="100%"/>
      <br/><b>14 · Case 1: Turn 60° Left</b>
      <br/><sub>「向左转弯六十度」 · <code>2.1s</code></sub>
    </td>
    <td width="33.3%" align="center" valign="middle">
      <sub><b>Independent seed verification</b><br/><code>audit_seed202620</code>: <b>14/14 (100%)</b><br/><code>audit_seed202699</code>: <b>14/14 (100%)</b><br/>Combined: <b>28/28 (100.0%)</b> · 0 falls · 0 collisions.<br/><br/>(Note: Stage 7 GIFs show early pre-clean terrain textures; Stage 10/11 GIFs show the upgraded HD 1280×720 arena & real elliptic 5-finger contact engine.)</sub>
    </td>
  </tr>
</table>

---

## 🧠 Architecture & Algorithms / 架构与核心算法

```mermaid
flowchart LR
    NL["Natural Language / 自然语言指令<br/>(ZH / EN, Single / Compound / Parallel)"] --> ENC["BGE-small-zh-v1.5 INT8<br/>512-D (0.90 ms CPU)"]
    ENC --> S1["Stage 1: Terrain & Intent Parser<br/>CASE_1_DIRECT vs CASE_2_COMPOSED"]
    S1 --> S2["Stage 2: Non-Privileged Visual Gate<br/>128×128 Ego RGB-D (No GT Leaks)"]
    SIM["Isaac Lab 3 · Newton / MJWarp<br/>53-DoF G1 + Inspire FTP (12 Mimic)<br/>Elliptic Contact dt=0.001s"] -->|"RGB-D + 72-D Proprio"| SHM1["POSIX SharedMemory<br/>Observation Slot"]
    SHM1 --> S2
    SHM1 --> VIS["Frozen DINOv2-small<br/>5-Region Spatial Pyramid (1920-D)"]
    VIS --> WM["Sub-30M Latent World Model<br/>(GRU 5.7M / Mamba-2 7.0M Core)<br/>SimNorm z ∈ ℝ²⁵⁶ + FiLM(g)"]
    WM <-->|"Native FP16 + CUDAGraph<br/>N=256, H=10, it=3 (7.47 ms)"| PLAN["Trust-Region CEM / MPPI<br/>Async 5–10 Hz Brain"]
    PLAN -->|"a_{0:H-1} ∈ ℝ⁸"| SHM2["POSIX SharedMemory<br/>Command Slot + Watchdog"]
    S2 --> CTRL["Stage 3: Dual-Mode Controller (50–200 Hz)<br/>Mode 1: Direct Skills (Stairs / Jump / FtpPick / Wave)<br/>Mode 2: Low_Level_balance + 10k PPO Residual + WBC"]
    SHM2 --> CTRL
    CTRL -->|"29-DoF Torques + 12 Active Fingers"| SIM
```

---

<a name="-english"></a>
## 🇬🇧 English

### 1. Problem Formulation & Sub-30M World Model
We design a **compact latent world model** (TD-MPC2 / JEPA style) constrained strictly to **5M–30M total parameters** (including the frozen vision backbone) so both training and real-time model-predictive control run comfortably on a single **8 GB consumer GPU (RTX 5070 Laptop GPU)**:

- **Visual Representation (`models/vision_backbone.py`)**: Frozen `facebook/dinov2-small` (`22.057M` params) upgraded with a **5-region Spatial Pyramid `[CLS, Left, Center, Right, Lower-Near]` → `1920-D`** descriptor at **zero extra vision parameters**. Unlike global patch averaging, spatial pooling preserves left/right bearing cues critical for doorway centering and pillar slalom.
- **Multimodal Encoder & Latent Dynamics (`models/world_model.py`, `models/dynamics.py`)**:
  - Encodes vision features `1920-D` + proprioception `72-D` into a SimNorm-normalized latent state $z_t \in \mathbb{R}^{256}$.
  - Two interchangeable recurrent backbones with exact $O(1)$ single-step inference `step(z_t, a_t, h_t)`:
    - **`GRUDynamics`** (`g1_gru_v3`: `5.673M` core / `27.730M` total) — **default online planner**, fast on Blackwell SM120 / CUDA 13.0 without custom CUDA kernels.
    - **`Mamba2Dynamics`** (`g1_mamba2`: `7.000M–7.156M` core / `29.056M–29.212M` total) — pure-PyTorch Structured State Space Duality (SSD) for cross-benchmark evaluation (`lerobot/pusht`) and offline return prediction.
  - **Language Conditioning**: FiLM modulation from frozen `BAAI/bge-small-zh-v1.5` (`512-D`, quantized to INT8 CPU at `0.90 ms`).
  - **Joint Training Objective** (with stop-gradient EMA target encoder $\bar{z}_{t+h}$):
    $$\mathcal{L} = \sum_{h=1}^{H} \rho^{h-1} \Big( \underbrace{\|\hat{z}_{t+h} - \text{sg}(\bar{z}_{t+h})\|_2^2}_{\text{Latent Consistency}} + \lambda_r \ell_r(\hat{r}_{t+h}, r_{t+h}) + \lambda_v \ell_v(\hat{Q}_{t+h}, G_{t+h}) + \lambda_\pi \|\mu_\pi(\hat{z}_{t+h}, g) - a_{t+h}\|_2^2 \Big)$$
  - **Dataset Mix (`data/`)**: 410 G1 episodes (`26,230` frames) combining **70% policy rollouts + 30% noise/collision/failure trajectories** plus 100 closed-loop **DAgger refinement** episodes; cached as offline `.pt` features (`276 MB` peak VRAM during extraction).

### 2. GPU-Parallel FP16 / CUDAGraph Trust-Region MPC (`planners/latent_planner.py`)
At every decision step, the async world model thread samples $N=256$ action sequences over horizon $H=10$ (`8-D` high-level command + skill trigger vector `[vx, vy, vyaw, gait_mod, jump_trig, stair_trig, grasp_trig, stop_wave_trig]`) and runs $3$ iterations of **prior-regularized trust-region CEM (or MPPI)**:

$$J(a_{0:H-1}) = \sum_{h=0}^{H-1} \gamma^h \hat{r}(\hat{z}_h, a_h, g) + \gamma^H \min_k \hat{Q}_k(\hat{z}_H, g) - \lambda_{\text{prior}} \sum_{h=0}^{H-1} \gamma^h \|a_h - \mu_\pi(\hat{z}_h, g)\|_2^2 - \lambda_{\text{sm}} \sum_{h=1}^{H-1} \|a_h - a_{h-1}\|_2^2$$

The trust-region penalty prevents CEM from exploiting reward-model hallucinations in out-of-distribution action regions. Keyed **`CUDAGraph` replay** on native **FP16** weights (`10.86 MiB`, EMA stripped) cuts standalone GPU planning latency from **`32.29 ms` (FP32) → `7.47 ms` (133.4 Hz, 4.32× speedup, bit-exact `0.0` diff vs eager)**.

### 3. Dual-Mode Instruction Layer, Visual Gate & Real Physics (`language/`, `perception/`, `control/`, `envs/`)
1. **Stage 1 — Instruction Clarification (`language/parser.py`)**: Explicitly resolves `terrain_type` (`flat`, `stairs`, `doorway_room`, `low_obstacle`, `pillars`, `table_cup`, `complex_rough`, `compound_arena`) and task sequence before routing:
   - **`CASE_1_DIRECT_SKILL`**: Single verified action on clear terrain → invokes `Action_research` / `Visual` controllers directly (`G1_Waving`, `WBC Jump`, `WBC AlternatingStairs`, `G1_Walk`/`G1_Turning`, `FtpPick` 5-finger grasp).
   - **`CASE_2_COMPLEX_COMPOSED`**: Rough terrain, multi-stage chains (`hurdle → room → cup`, `pillar → stairs`), or parallel overlays (`walk + wave`) → composed over `LowLevelBalanceComposer` (`SkillScheduler`, `compose_parallel`, `min_jerk` blending, `ResidualCompensator`, **10,112-step PPO residual policy**) + `WBC Locomotion(mode=3)`.
2. **Stage 2 — Non-Privileged Egocentric RGB-D Gate (`perception/visual_grounding.py`)**: Strictly no ground-truth world coordinates are leaked to perception or planners. Online HSV + depth geometry confirms cup 3D offset, blue doorway center, hurdle bar range, orange pillars, staircase, and rough course before engaging motion.
3. **Stage 3 — 53-DoF Inspire FTP Hand Physics in Isaac Lab 3 (`envs/isaac_g1_env.py`)**:
   - Sub-process USD generation (`envs/isaac_comprehensive_scene.py`) prevents pre-boot `pxr` imports so **12/12 `NewtonMimicAPI` finger coupling constraints** load faithfully (`eq_solref=[0.003, 1.0]`).
   - Elliptic contact solver (`dt=0.001 s, cone="elliptic", impratio=10.0, mu=0.95/0.90`) with an embedded **24-segment hollow open-top dynamic red cup** (`wall_mu=1000.0`).
   - **Real tactile 5-finger grasp (`FtpPick`)**: Requires physical lift `≥ 0.10 m`, lift hold `≥ 0.60 s`, and 5-digit tactile hold `≥ 0.50 s` (plus upturned left-palm `BASE_SUPPORT`). Zero kinematic cheat attachments!
4. **Live-Pose Continuous Handoff & Stability Hardening**:
   - Every command starts directly from the robot's **live current pose** (`reset_to_spawn=False` by default), using `transition_to_safe_stand()` (`0.36 s` min-jerk joint blend) and orthogonal corridor escape routes across zones.
   - **Stairs hyperextension & handoff fix**: Setting `com_height_m=0.65` in `AlternatingStairs` eliminates the right-knee `-0.087 rad` hyperextension Jacobian sign-flip when launching from `g1_flat_1` stance; requiring **both feet flat on ground in `Double support`** (`max(lfz, rfz) < 0.055`, `|lfz-rfz| < 0.025`, `spd < 0.12`) eliminates mid-stride exit falls.
   - **Adult-pace rough terrain & 10k-step RL balance (`rl/train_balance_composer_ppo.py`)**: Trained on exact `g1_ftp_frames.xml` (`34.7577 kg`, 16 parallel envs, `10,112` vector steps / `161,792` transitions in `44.7 s`) with 25–75 N push disturbances — fall rate dropped `100% → 0.0%`, tilt `6.50° → 5.49°`, velocity error `0.287 → 0.202 m/s`.

---

<a name="-简体中文"></a>
## 🇨🇳 简体中文

### 1. 小参数潜空间世界模型（5M ~ 30M）
本项目针对 **RTX 5070 8GB 消费级显存**，构建了总参数（含冻结视觉骨干）严格控制在 **5M ~ 30M** 区间内的潜空间世界模型大脑（参考 TD-MPC2 / JEPA）：

- **空间金字塔视觉编码（`models/vision_backbone.py`）**：冻结 `facebook/dinov2-small`（22.057M），在不增加任何视觉参数的前提下将特征升级为 **5 区域空间金字塔 `[CLS, 左, 中, 右, 近地]` → `1920-D`**，保留左右方位信息，解决全局均值池化导致的穿门偏心和撞框问题。
- **双动力学骨干与 $O(1)$ 单步推演（`models/dynamics.py`）**：
  - **`GRUDynamics`**（`g1_gru_v3`：可训练核心 **5.673M**，总计 **27.730M**）—— 默认在线规划骨干，无需定制 CUDA 算子即可在 Blackwell SM120 / CUDA 13.0 上高速运行。
  - **`Mamba2Dynamics`**（`g1_mamba2`：核心 **7.000M–7.156M**，总计 **29.056M–29.212M**）—— 纯 PyTorch 实现的 SSD 状态空间模型，在离线累计回报预测及开源 `lerobot/pusht` 基准上表现优异。
- **联合损失与数据分布**：结合 EMA stop-gradient 目标编码器、FiLM 语言条件调制、潜空间一致性 + 奖励预测 + 集成价值 + 策略先验损失；数据集含 **410 条 G1 轨迹（26,230 帧）**（**70% 策略 + 30% 探索/碰撞/失败轨迹** + 100 条 DAgger 闭环纠偏），离线视觉特征缓存峰值显存仅 **276 MB**。

### 2. 参数量化与 GPU 并行 FP16 + CUDAGraph 信赖域规划
异步规划线程（5–10 Hz）在共享内存观测槽读取最新潜状态后，在 GPU 上并行展开 $N=256$ 条、步长 $H=10$ 的 8 维动作序列，迭代 3 轮信赖域先验正则 CEM / MPPI，避免世界模型在数据稀疏区利用奖励幻觉。

经 `scripts/quantize_models.py` 量化与 `CUDAGraph` 图捕获优化后：
- **`g1_gru_v3` FP16 去 EMA 裁剪权重**：`29.044 MiB → 10.856 MiB`（**-62.6%**），10 步盲推余弦相似度对比 FP32 达 **`1.000000`**。
- **独立 GPU 规划延迟（`N=256, H=10, it=3`）**：`32.29 ms`（FP32）→ **`7.47 ms`（FP16 原生 + CUDAGraph，133.4 Hz，4.32× 加速，与 eager 误差 `0.0`）**。
- **`BAAI/bge-small-zh-v1.5` CPU 动态 INT8**：`91.388 MiB → 54.673 MiB`（**-40.2%**），编码 P50 `3.24 ms → 0.90 ms`（**3.60× 加速**），默认接入 `LanguageEncoder`。
- **10k PPO 残差策略 ONNX**：`225.05 KB → 61.54 KB`（`-72.7%`），运行时 `policy.onnx` 开启 `ORT_ENABLE_ALL + 单线程` 后仅 **`4.31 µs`**。

### 3. 双模式指令路由、非特权视觉门控与真实五指物理引擎
1. **指令层明确地形与意图（`language/parser.py`）**：先解析 `terrain_type` 与子任务链，再分流至：
   - **模式 1（`CASE_1_DIRECT_SKILL`）**：视觉确认后直接调用 `Action_research` / `Visual` 既有技能（挥手、原地跳、上下楼梯、转向、直行、五指抓杯）。
   - **模式 2（`CASE_2_COMPLEX_COMPOSED`）**：复杂起伏地形、跨区域多阶段串联（绕柱→楼梯、跨栏→入室→拿杯）及并行叠加动作（边走边挥手），构建于 `LowLevelBalanceComposer` + **10,112 步 PPO 平衡组合残差策略** + `WBC Locomotion(mode=3)` 之上。
2. **非特权第一视角 RGB-D 视觉门控（`perception/visual_grounding.py`）**：严禁向感知或规划器泄漏仿真真值坐标，全程仅依赖 128×128 躯干相机 RGB-D 确认目标。
3. **Isaac Lab 3 全栈 53-DoF Inspire FTP 真实物理引擎**：
   - 子进程生成 USD（主进程绝不在启动前导入 `pxr`），严格断言 **12/12 `NewtonMimicAPI` 五指耦合约束**生效。
   - 对齐椭圆接触参数（`dt=0.001, cone="elliptic", impratio=10.0`）并内嵌 **24 段空心开口红色动态水杯（`wall_mu=1000.0`）**；抓杯验收要求真实抬升 `≥ 0.10 m`、保持 `≥ 0.60 s` 且五指持续触碰 `≥ 0.50 s`（支持左手仰掌 `BASE_SUPPORT` 承托）。
4. **实时位姿无缝接力与楼梯切换零跌倒修复**：
   - 默认 `reset_to_spawn=False`：每次下达指令直接从机器人**当前实时位置**出发，不回原点；配套北翼外道/南翼外道/房间门洞正交脱困航点与跳跃后方楼梯净空检测（`<0.85 m` 时自动前移 `1.05 m`）。
   - **楼梯两处跌倒根因已彻底修复**：将 `com_height_m` 调整为 **`0.65`** 消除从 `g1_flat_1` 接入时右膝触及 `-0.087 rad` 过伸限位引发的雅可比反号锁腿；等待**双足均平落地面且处于 `Double support`** 后再置 `stairs_descended=True`，彻底杜绝收尾切回 `safe_stand` 时的前栽摔倒。

---

## 📊 Benchmarks & Figures / 实验评估与图表

### Model Budget & Open-Loop Rollout (10-step Horizon)

| Model / Dataset | Frozen Backbone | Core Params | Total Params | Step-1 CosSim | 10-Step Mean CosSim | Reward MAE | Return Pearson $r$ | Peak Train VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`g1_gru_v3` (online default)** | DINOv2-small (22.057M) | **5.673M** | **27.730M** | **0.9790** | **0.9664** | **0.0554** | **0.8835** | **157.1 MB** |
| **`g1_mamba2` (pure-PyTorch SSD)** | DINOv2-small (22.057M) | **7.000M** | **29.056M** | 0.9714 | 0.9527 | 0.0740 | **0.9036** | 1,144.5 MB |
| **`pusht_mamba2` (`lerobot/pusht`)** | DINOv2-small (22.057M) | **6.980M** | **29.036M** | **0.9918** | **0.9873** | **0.0443** | **0.8648** | 1,144.0 MB |

### Quantization & Planning Latency (RTX 5070 Laptop GPU, 8151 MiB)

| Component | Baseline (FP32) | Optimized | Size Change | Latency P50 | Speedup | Accuracy Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **WM Planner (`N=256, H=10, it=3`)** | 32.29 ms (FP32) | **FP16 + CUDAGraph** | 29.04 → **10.86 MiB (-62.6%)** | **7.47 ms** (133.4 Hz) | **4.32×** | `cos=1.000000`, `diff=0.0` |
| **WM Planner (CPU INT8, `N=128`)** | 102.81 ms | Dynamic INT8 | 29.04 → **13.13 MiB (-54.8%)** | **87.88 ms** (11.3 Hz) | 1.17× | `cos=0.999951` |
| **BGE-small-zh-v1.5 (CPU)** | 3.24 ms | Dynamic INT8 | 91.39 → **54.67 MiB (-40.2%)** | **0.90 ms** | **3.60×** | `mean_cos=0.96011` |
| **10k PPO Residual ONNX** | 6.50 µs | `ORT_ENABLE_ALL` / INT8 | 225.1 → **61.5 KB (-72.7%)** | **4.31 µs** (FP32 ORT) | **1.51×** | `MAE=0.00028` |
| **Live In-Sim Async WM (HD 720p)** | 151–169 ms | FP16 + CUDAGraph | — | **37.5–45.4 ms** | **3.4–4.0×** | — |

<table width="100%">
  <tr>
    <td width="50%" align="center">
      <img src="docs/media/figures/quantization_comparison.png" width="100%" alt="Quantization Benchmark"/>
      <br/><sub>Quantization size & latency benchmark (FP32 vs BF16 vs FP16 vs INT8)</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/media/figures/rl_balance_composer_10k_curves.png" width="100%" alt="10k PPO Training Curves"/>
      <br/><sub>10,112-step PPO residual balance & composition RL (fall rate: 100% → 0.0%)</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/media/figures/eval_g1_gru_v3_reward_fit.png" width="100%" alt="GRU v3 Open Loop Reward Fit"/>
      <br/><sub><code>g1_gru_v3</code> 10-step open-loop rollout reward & return fit (<i>r</i> = 0.8835)</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/media/figures/eval_g1_gru_v3_horizon.png" width="100%" alt="GRU v3 Horizon Consistency"/>
      <br/><sub><code>g1_gru_v3</code> latent cosine similarity decay across horizon <i>h</i> = 1..10</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/media/figures/eval_g1_mamba2_reward_fit.png" width="100%" alt="Mamba-2 Reward Fit"/>
      <br/><sub><code>g1_mamba2</code> (pure-PyTorch SSD) open-loop reward fit (<i>r</i> = 0.9036)</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/media/figures/eval_pusht_mamba2_reward_fit.png" width="100%" alt="PushT Mamba-2 Reward Fit"/>
      <br/><sub><code>pusht_mamba2</code> on open-source <code>lerobot/pusht</code> (CosSim = 0.9873)</sub>
    </td>
  </tr>
</table>

---

## 📁 Repository Structure / 目录结构

```text
LatentBrain-Spec/
├── configs/                       # World model, planner, task & RL PPO YAML configs
├── models/                        # DINOv2 spatial pyramid, Mamba-2/SSD, GRU, WorldModel + EMA
├── data/                          # SequenceChunkDataset, HDF5 collector, DAgger & feature caching
├── planners/                      # GPU-parallel FP16 / CUDAGraph trust-region CEM & MPPI planner
├── language/                      # BGE-small-zh-v1.5 INT8 encoder & Stage-1 terrain/intent parser
├── perception/                    # Stage-2 non-privileged ego RGB-D VisualGrounder
├── control/                       # Read-only bridges to Action_research, Visual, Low_Level_balance & skills
├── envs/                          # Isaac Lab 3 comprehensive USD scene & 53-DoF Inspire FTP env
├── rl/                            # 10,000-step PPO residual balance & composition trainer
├── runtime/                       # POSIX SharedMemory bus & DualModeAutonomousExecutor
├── ui/                            # FastAPI + MJPEG HD dual-view Web console (3rd-person + 1st-person)
├── scripts/                       # env.sh, download_assets.py, quantize_models.py, random audit
├── assets/generated/              # Clean HSV-safe 1m concrete & room stone albedo textures
├── checkpoints/                   # Tracked tiny PPO ONNX policies & training metrics/curves
├── docs/media/                    # 24 optimized demo GIFs + 11 verified scientific/scene PNG figures
├── results/runs/                  # Compact JSON verification reports for all passing suites
├── tests/test_world_model_suite.py# 20 unit & integration tests (20/20 passed)
├── start.sh                       # One-click launcher for the HD Isaac Lab 3 Web UI console
├── train.py / eval.py / interact.py
├── ARCHITECTURE.md / TASK.md
└── Prompt/                        # Original project specification
```

---

## 🚀 Quick Start / 快速上手

### 1. Prerequisites / 环境依赖
- Ubuntu Linux + NVIDIA GPU (tested on **RTX 5070 Laptop GPU 8 GB**, CUDA 13.0)
- **Isaac Lab 3** (`isaaclab`, `isaaclab_newton`, `NewtonWarpRenderer`) + PyTorch 2.11 + `mujoco` + `onnxruntime` + `fastapi` + `uvicorn`
- External read-only sibling repositories & data root (configure paths via environment variables in [scripts/env.sh](scripts/env.sh)):
  - `ACTION_RESEARCH_ROOT` (Unitree G1 ONNX policies & WBC controllers)
  - `VISUAL_ROOT` (`g1_ftp.usdc`, `inspire_joint_map.json`, `FtpPick` / `StandingController`)
  - `UNITREE_DATA_ROOT` (datasets & pretrained `dinov2-small` / `bge-small-zh-v1.5`)

### 2. One-Click HD Web Console / 一键启动可视化控制台
```bash
./start.sh                       # Launches Isaac Lab 3 + 1280×720 HD UI window (auto-picks free port)
./start.sh --no-browser --port 8765
./start.sh --method mppi         # Switch planner between cem (default) and mppi
```
- **Center View / 中央主视图**: 1280×720 3rd-person orbit & panoramic toggle (`🗺️ 全景视角 / 跟随视角`)
- **Side Inset / 侧窗第一视角**: Sharpened torso RGB stream (`384×384`)
- **Bottom Input / 底部输入框**: Enter any Chinese or English command — **each new command starts from the robot's live current pose**!

Example commands / 示例指令：
- `先绕过前面的柱子，再上下楼梯`
- `原地站稳并挥手打招呼`
- `原地屈膝跳一下`
- `穿过门口进入前面的房间`
- `帮我拿起桌子上的红色水杯`
- `Jump over the hurdle ahead, then enter the room, and finally pick up the red cup on the table`
- `Walk forward while waving hello`

### 3. CLI, Training, Quantization & Verification / 命令行、训练、量化与测试
```bash
source scripts/env.sh

# Download pretrained models & open-source lerobot/pusht benchmark
"$DECISION_PYTHON" scripts/download_assets.py

# Generate clean HSV-safe arena textures
"$DECISION_PYTHON" scripts/generate_clean_arena_texture.py

# Train & evaluate sub-30M world models (offline feature cache, < 2 GB VRAM)
"$DECISION_PYTHON" train.py --config configs/world_model_gru.yaml
"$DECISION_PYTHON" eval.py --checkpoint checkpoints/g1_gru_v3/last.pt --out-dir results/eval_g1_gru_v3

# Quantize world model (FP16/INT8), BGE-small-zh (INT8) & PPO ONNX (INT8) + benchmark
"$DECISION_PYTHON" scripts/quantize_models.py

# Train 10,000-step PPO balance & composition residual policy (44.7 s)
"$DECISION_PYTHON" rl/train_balance_composer_ppo.py

# Interactive CLI REPL
"$DECISION_PYTHON" interact.py

# Run 14-task randomized Isaac Lab 3 video audit suite
"$DECISION_PYTHON" scripts/run_random_visual_audit.py --seed 202620

# Run full unit & integration test suite (20/20)
"$DECISION_PYTHON" -m pytest -v tests/test_world_model_suite.py
```

---

## License & Credits / 协议、声明与致谢
- **License / 开源协议**：[**MIT + No Claude**](LICENSE)（允许按 MIT 协议自由使用、修改与分发，附加条款：**未经书面许可禁止用于 Anthropic / Claude 模型及 Claude Code 等相关服务**）。
- Large `.pt` checkpoints, raw HDF5 datasets, heavy `.mp4` recordings, and machine-specific USD caches are excluded via `.gitignore` and can be reproduced directly with the scripts above.
- Built on top of **NVIDIA Isaac Lab 3 / Newton**, **Unitree G1**, **DINOv2**, **BGE-small-zh-v1.5**, and **LeRobot PushT**.
- Documentation index: [ARCHITECTURE.md](ARCHITECTURE.md) · [TASK.md](TASK.md) · [.agent/decisions.md](.agent/decisions.md).
