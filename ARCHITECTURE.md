# 架构与数据/控制契约（Small-Scale World Model Brain）

## 1. 系统总览与分层边界

本项目在既有 **运动控制系统（`Action_research`）** 与 **视觉感知闭环（`Visual`）** 之上构建 **小参数潜空间世界模型大脑（Decision-Making）**，实现“自然语言指令 → 潜空间世界模型前瞻推演规划（5–10 Hz）→ 异步共享内存安全桥接 → 底层高频运动控制（50–200 Hz）”的完整闭环。

```mermaid
flowchart TD
    User["自然语言指令 (中文/英文, 单步/并行/复合)"] --> Lang["Stage 1: 指令层明确地形 + 意图 + 执行分支 (language/parser.py)"]
    Lang --> VisGate["Stage 2: 非特权第一视角 RGB-D 视觉确认门控 (perception/visual_grounding.py)"]
    VisGate -->|"模式 1: CASE_1_DIRECT_SKILL"| Direct["直接调用 Action_research 既有技能 (control/direct_skills.py)"]
    VisGate -->|"模式 2: CASE_2_COMPLEX_COMPOSED"| Compose["Low_Level_balance 动作组合 + WBC Locomotion(mode=3) (control/low_level_composer.py)"]
    Sim["Isaac Lab 3 (Newton/MJWarp) · 53-DoF G1 Inspire FTP 五指灵巧手 · 全要素综合 USD 世界"] -->|"128x128 第一视角 RGB-D + 72D 本体"| VisGate
    Sim -->|"128x128 RGB + 72D 本体"| SHM_Obs["POSIX 共享内存观测槽"]
    SHM_Obs --> Enc["冻结 DINOv2-small 5区域空间金字塔 + Proprio MLP (z_t in R^256)"]
    Enc --> Brain["潜空间世界模型大脑 (5~10 Hz 异步线程, g1_gru_v3 / g1_mamba2)"]
    Brain <--> Planner["GPU 并行 bf16 CEM / MPPI 规划器 (N=256~512, H=8~15)"]
    Planner -->|"异步前瞻价值与动作建议"| SHM_Plan["POSIX 共享内存规划槽 (TTL/Watchdog)"]
    SHM_Plan --> Direct
    SHM_Plan --> Compose
    Direct -->|"G1_Waving / WBC Jump / AlternatingStairs / WBC HurdleVault / WBC ID+Inspire FTP 五指抓杯"| Sim
    Compose -->|"SkillScheduler + compose_parallel + min_jerk + ResidualCompensator + ppo_v2 + WBC Locomotion"| Sim
    Sim -.->|"单向离线旁路"| Eval["独立物理验收与双视角 MP4 / 分镜图审查 (严禁回流在线控制)"]
```

## 2. 参数量与 8GB 显存预算契约

| 组件 | 默认配置 | 参数量 | 训练时状态 |
| --- | --- | --- | --- |
| 视觉骨干 (`VisualBackbone`) | `facebook/dinov2-small`（可选 `resnet18` / `mobilenet_v3_small`） | 22.06M（`resnet18`: 11.18M；`mobilenet_v3_small`: 1.52M） | **完全冻结（特征预提取缓存）** |
| 本体 + 视觉融合编码器 (`MultimodalEncoder`) | MLP + SimNorm (`d_z=256`) | ~0.65M | 可训练（配合 EMA Target Encoder） |
| 语言目标条件投影 (`LanguageGoalProjector`) | FiLM / Gated Projection (`512 -> 256`) | ~0.40M | 可训练 |
| 动力学推演模型 (`Mamba2Dynamics` / `GRUDynamics`) | 4 层 Mamba-2/SSD (`d_model=384`)，支持 `O(1)` 单步 `step()` | ~3.60M | 可训练 |
| 奖励 / 集成价值 / 策略先验头 (`PredictionHeads`) | Goal-Conditioned Reward + 3×Q/V Ensemble + Prior | ~1.50M | 可训练 |
| **可训练世界模型核心总计** | — | **~6.15M** | 严格位于 5M ~ 30M |
| **含冻结 DINOv2-small 整机世界模型总计** | — | **~28.21M** | **严格位于 5M ~ 30M** |

- **特征缓存显存约束**：离线训练加载预提取 `.pt` 视觉特征，RTX 5070 8GB 上训练峰值显存控制在 **< 1.5 GB**。
- **在线规划显存与延迟约束**：推理全程启用 `torch.amp.autocast('cuda', dtype=torch.bfloat16)`，单次 CEM/MPPI（`N=256~512, H=8~12, iters=4~6`）显存 < 1.5 GB、目标延迟 < 30 ms（支持 >= 30 Hz，远超 5–10 Hz 约束）。

## 3. 时空、观测与动作数据契约

### 3.1 坐标系与传感器
- 物理与几何单位严格采用 SI（m, rad, s, N, Nm）。
- MuJoCo 相机安装在 `torso_link` 相对位置 `(0.12, 0.0, 0.30) m`，俯仰角与 `Visual/ARCHITECTURE.md` 保持一致；输出 `rgb_obs` 为 `(3, 128, 128)` `uint8`（CHW，RGB 序）。
- 本体状态 `proprio_obs`（默认 `D_s = 72` `float32`）：
  - `joint_pos` (29, MuJoCo 关节序)
  - `joint_vel` (29, rad/s)
  - `projected_gravity` (3, 机体系)
  - `base_ang_vel` (3, rad/s, 机体系)
  - `base_lin_vel` (3, m/s, 机体系估计)
  - `base_height` (1, m)
  - `foot_contact` (2, float 0/1)
  - `ee_status` (2, 抓取接触/载荷标志)
- 严格遵循特权隔离原则：世界模型在线推理与规划**仅接收** `rgb_obs`、`proprio_obs` 与 `language_instruction`（及其编码 `g_lang`），严禁将仿真真值障碍坐标或布局 JSON 注入世界模型输入。

### 3.2 高层世界模型动作空间（`D_a = 8`, `float32`, 范围 `[-1, 1]`）
- `a[0]`: 前进速度指令 `vx_norm`（映射至 `[-0.4, 1.2] m/s`）
- `a[1]`: 侧移速度指令 `vy_norm`（映射至 `[-0.4, 0.4] m/s`）
- `a[2]`: 偏航角速度指令 `vyaw_norm`（映射至 `[-1.0, 1.0] rad/s`）
- `a[3]`: 步态/速度模式调节（低速精准 vs 快速行走）
- `a[4]`: 跳跃过障技能触发（`> 0.5` 触发 `g1_jump` / WBC 跳跃）
- `a[5]`: 上下楼梯技能触发（`> 0.5` 触发 WBC `AlternatingStairs`）
- `a[6]`: 抓杯举升技能触发（`> 0.5` 触发双臂对准抓取并抬升水杯）
- `a[7]`: 停止/挥手/完成保持触发（`> 0.5` 触发稳定停步或挥手）

### 3.3 自采交互数据集 HDF5 契约
存储路径：`/home/violet/WorkSpace/Data/Embodied_AI/Unitree_G1/g1_world_model_hdf5/`
每个 episode（`ep_XXXXXX` group）包含：
- `rgb_obs`: `(T, 3, 128, 128)` `uint8`
- `proprio_obs`: `(T, D_s)` `float32`
- `action`: `(T, D_a)` `float32`
- `reward`: `(T, 1)` `float32`
- `done`: `(T, 1)` `bool`
- Attributes：`task_name`, `instruction`, `trajectory_type`（`policy` 占 70%，`explore_noise` / `collision_fail` 占 30%）, `seed`, `success`, `control_hz`

## 4. 异步通信与安全门禁契约
- **唯一控制权**：底层仿真执行器（29-DoF 力矩 / 位置目标）只由高频控制线程写入，规划线程仅写入高层动作缓冲，严禁双源写关节。
- **Watchdog & TTL**：共享内存计划槽包含 `sequence`（严格递增）、`timestamp_s`（单调时钟）、`ttl_s`（默认 0.5 s）。若规划超时或失效，门禁立即衰减速度至 0 并维持平衡站立；若检测到倾角超限或跌倒，立即锁停（latch fault）直到显式 `reset()`。
- **真机边界**：未连接任何 Unitree 真机或 DDS 接口，所有测试均在本地仿真完成。
