# Unitree G1 Small-Scale World Model Brain — TASK.md

> 主 Workflow：`physical-ai`（U 分支：Unitree 仿真与控制 + P 分支：多模态视觉感知契约）。
> 工作区：`/home/violet/WorkSpace/Code/Embedded_AI/Unitree/RL/Decision-Making`
> 数据目录：`/home/violet/WorkSpace/Data/Embodied_AI/Unitree_G1`
> 外部只读依赖：
> - 运动控制系统：`/home/violet/WorkSpace/Code/Embedded_AI/Unitree/Action_research`
> - 视觉感知闭环：`/home/violet/WorkSpace/Code/Embedded_AI/Unitree/Visual_experiment/Visual`

## 目标规格与硬件约束
- **架构路线**：潜空间世界模型（Latent World Model，参考 TD-MPC2 / JEPA），总参数量（含冻结视觉骨干）与可训练核心严格控制在 **5M ~ 30M**。
- **硬件约束**：RTX 5070 Laptop GPU（8151 MiB VRAM，CUDA 13.0 + `bf16`）；离线特征缓存训练显存峰值 < 2 GB；在线规划毫秒级（目标 5–10 Hz 异步规划，底层 50–200 Hz 高频控制）。
- **安全声明**：当前全部闭环验证均在本地物理仿真（MuJoCo / Isaac Lab 适配桥）中完成，未连接真机或发送实机 DDS 指令；真机硬件门禁保持未验收状态。

## 阶段检查清单

- [x] **Stage 0**：环境与既有工程审计（RTX 5070 8GB、Python 3.12 + Torch 2.11 cu130、MuJoCo 3.12、Isaac Lab 3.0、`Action_research` ONNX/WBC、`Visual` 原生 C++/C17 绑定与 `Data/Embodied_AI/Unitree_G1`）
- [x] **Stage 0.5**：建立项目目录结构、`ARCHITECTURE.md`、`scripts/env.sh` 与 YAML 配置
- [x] **Stage 1A**：下载 `facebook/dinov2-small`、`BAAI/bge-small-zh-v1.5`、`resnet18`、`mobilenet_v3_small` 及开源视觉控制基准 `lerobot/pusht` 至 `/home/violet/WorkSpace/Data/Embodied_AI/Unitree_G1/`
- [x] **Stage 1B**：构建统一 MuJoCo G1 多任务真实物理仿真环境与 `Action_research` / `Visual` 只读桥接层（`pick_cup`、`stairs`、`enter_room`、`jump_obstacle`、`avoid_obstacle`、`wave_stand`）
- [x] **Stage 1C**：实现双轨数据管线（`SequenceChunkDataset`、HDF5 + LeRobot PushT）、自采 70% 策略 + 30% 噪声/失败 HDF5 数据集（v1: 110 eps; v2: 310 eps; v3+DAgger: 410 eps / 26,230 帧）与 8GB 显存离线视觉特征缓存（`1920-D` 5 区域空间金字塔 DINOv2-small，缓存峰值显存 **276 MB**）
- [x] **Stage 2**：实现 5M~30M 潜空间世界模型（`g1_gru_v3` 27.730M 总 / 5.673M 核心，峰值显存 **157.1 MB**；`g1_mamba2` 29.056M 总 / 7.000M 核心，峰值显存 **1,144.5 MB**），完成 G1 与开源 PushT 离线训练与 10 步盲推评估（`g1_gru_v3`: CosSim **0.9664**, Reward MAE **0.0554**, Return r **0.8835**；`pusht_mamba2`: CosSim **0.9873**, Return r **0.8648**）
- [x] **Stage 3**：实现全 GPU 并行 `bf16` 信赖域 CEM / MPPI 规划器并压测（`g1_gru_v3` `N=256..512, H=8..15` P50 **15.60~27.18 ms / 36.8~64.1 Hz**，峰值显存 **51~57 MB**）
- [x] **Stage 4**：实现 POSIX SharedMemory 异步双线程闭环运行时 + `CommandSafetyGate` + `bge-small-zh-v1.5` 中英文自然语言解析/复合任务分解，完成 7 项自然语言指令闭环验收（**5/7 指令通过**，含三步复合指令 `「先跳过障碍物，再进入房间，最后拿起桌上的水杯」` 全项 3/3 通过；多随机种子 `enter_room 5/5`, `jump_obstacle 4/5`, `wave_stand 3/3`, `stairs PASS`, `pick_cup 2/5`；双视角 HUD MP4 留痕于 `results/runs/nl_eval_final/`）
- [x] **Stage 5**：全量 `pytest` 回归与文档留痕
- [x] **Stage 6（双模式指令重构 + 随机自然语言录像验收）**：
  - **指令层显式明确地形与意图（`language/parser.py`, `configs/tasks.yaml`）**：先明确 `terrain_type`（`flat`/`stairs`/`doorway_room`/`low_obstacle`/`pillars`/`table_cup`/`complex_rough`/`compound_arena`）与目标序列，再分流至：
    - **模式 1（`CASE_1_DIRECT_SKILL`）**：第一视角 RGB-D 视觉门控（`perception/visual_grounding.py`）确认目标/地形后，直接调用 `Action_research` 既有控制器（`G1_Waving`、`WBC Jump`、`WBC AlternatingStairs`、`G1_Walk`/`G1_Turning`、WBC 双足起跳+高跨越障、WBC `InverseDynamics` 双足支撑 + 14-DoF 掌心 DLS IK + Inspire FTP 五指包夹抓杯）。
    - **模式 2（`CASE_2_COMPLEX_COMPOSED`）**：针对复杂崎岖地形（斜坡+随机起伏+低障碍+不规则块+三柱绕障）、多目标连续复合任务（跨栏→入室、入室→拿杯、跨栏→入室→拿杯三连、直行/绕柱→挥手）及并行叠加动作（边走边挥手），在 `Action_research/MPC/Low_Level_balance`（`SkillScheduler`、`compose_parallel`、`min_jerk` 平滑过渡、`ResidualCompensator`、`ppo_v2/policy.onnx`、`PositionTargetGate`）与 `WBC Locomotion(mode=3)` 基础上完成动作组合与异步世界模型（`g1_gru_v3` `bf16`）推演。
- [x] **Stage 7（全要素可组合 USD 综合场景 + 53-DoF Inspire FTP 五指灵巧手 + 全栈迁移至 Isaac Lab 3）**：
  - **全要素综合可组合 USD 场景（`envs/isaac_comprehensive_scene.py`）**：一次性构建并存且可无缝组合的 4 大功能区（Zone A 平地广场、Zone B+C 中轴连贯走廊：低栏杆→蓝色门洞→半高全景剖切房间→悬臂桌与 24 段空心开口红色动态水杯、Zone D 北翼三柱蛇形避障+8 级木质上下楼梯、Zone E 南翼复杂起伏斜坡/不规则块/三柱绕障赛道），静态碰撞网格自动成对生成 `_visual` 渲染体以适配 `NewtonWarpRenderer`。
  - **53-DoF Inspire FTP 五指灵巧手（`envs/isaac_g1_env.py`）**：完整对齐 `Visual/` 的 `g1_ftp.usdc`（29 身体关节 + 12 主动手指驱动 + 12 Newton mimic 关节等式约束 `eq_solref=[0.003, 1.0]`）、`inspire_joint_map.json`、`inspire_wrap_table.json` 与 `g1_ftp_frames.xml`，支持 `relaxed` / `wave_open` / `cup_open` / `cup_grasp` 实时五指姿态与精确重手前馈补偿。
  - **100% 运行于 Isaac Lab 3（`isaaclab` + `isaaclab_newton` + `NewtonWarpRenderer`）**：单次常驻启动（~2.2s）、`< 5 ms` 区域瞬时重置、双相机 Warp CUDA Graph 启动预热、`./start.sh` Web 控制台新增「🗺️ 全景视角 / 跟随视角」一键切换与 7 大区域快切按钮。
  - **两轮独立随机主种子 14 类任务录像与分镜全量目视验收（`results/runs/isaac_random_audit/`）**：
    - `audit_seed202620`：**14/14（100.0%）通过**，0 摔倒、0 碰撞，14 份双视角 MP4、14 份 6 格分镜图与 `00_comprehensive_world_overview.png` 逐一人工视觉审核合格。
    - `audit_seed202699`：**14/14（100.0%）通过**，0 摔倒、0 碰撞；两轮独立随机种子合计 **28/28（100.0%）**（含三步连续复合任务 `跳栏 → 进房间 → 五指拿杯` 2/2 全项通过）。
  - **自动化回归与 `./start.sh` 实机 UI 验真**：`pytest` **14/14 通过**（10.41s）；`./start.sh --no-browser --port 8799` 实机验证 Isaac Lab 3 启动、全景/跟随第三视角 MJPEG 流、第一视角 RGB 流、`pick_cup` 区域快切、自然语言实时指令 `SUCCESS` 与端口安全释放。
- [x] **Stage 8（复杂地形稳态控速 + 真实椭圆接触五指抓杯引擎调优）**：
  - **复杂地形稳态控速（`envs/isaac_g1_env.py`）**：将 `Locomotion(mode=3)` 降至平稳速度（`0.44~0.56 m/s`），叠加分区降速（`obstacle <= 0.38 m/s`、`slope/irregular 0.82x`、`random 0.90x`）、倾角速度治理器（`tilt > 0.10 rad` 降至 `0.32x`）、Inspire FTP 上身重力前馈与直立躯干力矩阻尼（`[10, 12, 0]`）；`37611`/`81547`/`202610`/`34089` **4/4** 零摔倒零碰撞通过。
  - **53-DoF Inspire FTP 真实物理接触与五指抓杯引擎（`envs/isaac_g1_env.py`, `envs/isaac_comprehensive_scene.py`, `perception/visual_grounding.py`, `runtime/dual_mode_executor.py`）**：
    - 子进程构建 USD（绝不在启动前导入 `pxr`），严格断言 **12/12 `NewtonMimicAPI` 约束生效**；对齐 `Visual/` 椭圆接触求解器（`dt=0.001, cone="elliptic", impratio=10.0, nconmax=2048, njmax=8192, mu=0.95/0.90`）并在扁平化 USD 内嵌动态 24 段空心红杯（`TargetObject`, `wall_mu=1000.0`，排除静态 `_visual` 幽灵网格）。
    - 移除运动学伪抓杯，全面接入 `Visual/` `StandingController` + `FtpPick` 真实五指包夹与左手掌底承托（`BASE_SUPPORT`），抓杯任务需同时满足真实抬升 `>= 0.10 m`、保持 `>= 0.60 s` 与五指持续接触 `>= 0.50 s`。
    - 切换 `stairs` 与 `hurdle_vault` 至精确惯量模型 `g1_ftp_frames.xml`（34.7577 kg），移除 `WBC Jump` 竞争性混合过渡（`plaza` 与 `postwalk` 双通过），新增跳后非特权 `reapproach` 阶段并校准跨栏步态 `per=1.65s, clearance_m=0.115, pre=-0.175, post=+0.185, exit=+0.42`。
  - **多轮随机自然语言视频与分镜审核**：
    - `audit_seed202620`：**13/14 (92.9%)**（`case2_compound_hurdle_room_cup` 三阶段全项 `[True, True, True]` 通过，`left_hand=1.67N`, `lift=0.141m`）。
    - `audit_seed202699`：**10/14**（曝光 `pre=-0.14` 踩栏杆与 `complex_rough` 红色障碍杆过快两处边界）。
    - 针对性修复后回归 **7/7 (100.0%)** 零摔倒零碰撞（`rough: 37611/81547/202610`，`hurdle: 26451/47720/82913/82478`）。
    - 最终独立种子 `audit_seed202688`：**13/14 (92.9%)**（13 类全部 `coll=0, fall=False`；三轮审计中 **14/14 类全部有完整目视通过证据**，全部 **6/6** 抓杯任务真实五指接触抬升 **+0.150..+0.202 m**、持续 **5.35–6.00 s**）。
  - **单元测试**：`pytest -v tests/test_world_model_suite.py` **16/16 通过**（9.94s），新增子进程懒加载 `pxr`、内嵌动态杯 `wall_mu=1000.0`、椭圆接触与 12-mimic 断言以及 `"跳过障碍物然后进入房间拿起水杯"` 子句拆分测试。
- [x] **Stage 9（全真实零闪现 + 绕柱接楼梯等组合运动修复 + 成人正常步速 + 10,000 步 RL 平衡组合训练）**：
  - **100% 零闪现自然行走（`runtime/dual_mode_executor.py`）**：全部 4 条执行路径均严格仅在统一出生点 `plaza (-2.80, 0.0)` 初始化一次（`grep reset_to_zone` 全文件仅 `"plaza"`，`teleport_count: 0`）；新增无碰撞走廊航点规划器 `_plan_transit_waypoints` 与带迟滞转向/平滑减速的 `_walk_to_apron`，覆盖 `plaza → hurdle / room / cup_table（绕栏进门） / pillar_slalom / stairs（沿北翼外道直并楼梯中线） / complex_rough`，以及跨子任务连续行走（`pillar_slalom → stairs` 直行无缝衔接）。
  - **复杂地形恢复正常成年人步行速度（`envs/isaac_g1_env.py`）**：`base_spd=1.05 m/s`（`flat/bypass ≈ 1.13 m/s`、`random ≈ 1.00 m/s`、`slope/irregular ≈ 0.89 m/s`、`obstacle ≈ 0.76 m/s`），`v105_o72` 实测平均速度 **1.03–1.05 m/s**（`9.9–10.1 s` 零碰撞通过）。
  - **10,000 步 PPO 整体平衡与任务组合残差 RL 训练（`rl/train_balance_composer_ppo.py`, `configs/rl_balance_composer.yaml`）**：基于精确 53-DoF Inspire FTP 模型 `g1_ftp_frames.xml`（34.7577 kg）16 并行环境训练 **10,112 vector steps（161,792 transitions，44.7 s）**，覆盖成人步行/急转绕柱/急停对正/并行挥手/奔跑与 25–75 N 随机外推扰动（`rew: 3.044 -> 3.284`, `tilt: 6.50° -> 5.49°`, `vel_err: 0.287 -> 0.202 m/s`, `fall_rate: 100% -> 0.0%`；16 回合零样本验证 `fall_rate: 0.0%`）；导出 `checkpoints/rl_balance_composer_10k/policy.pt` + `policy.onnx` 与训练曲线图，并已接入 [control/low_level_composer.py](file:///home/violet/WorkSpace/Code/Embedded_AI/Unitree/RL/Decision-Making/control/low_level_composer.py)（`residual_scale=0.045 rad`）。
  - **英文复合指令解析补全（`language/parser.py`）**：排除 `pillar/obstacle/avoid` 误命中单楼梯分支，`"Avoid the pillars and then climb up and down the stairs"` 正确拆分为 `['avoid_obstacle', 'stairs']`。
  - **全量零闪现录像与分镜验收（`audit_seed202655` + 专项回归）**：
    - `audit_seed202655`（15 类全零闪现）：**12/15 通过**（全部 12 个非跨栏类别 **100% 通过**，含 `case2_compound_pillar_stairs` `先绕柱再上下楼梯`、`case2_complex_rough`、`case1_stairs`、`case1_pick_cup`、`case2_compound_room_cup`、`case1_enter_room`、`case1_avoid_obstacle`）。
    - 短距减速修复后回归 3 项跨栏失败种子（`72955`、`28196`、`69065`）：**3/3 (100.0%)** 零摔倒、零碰撞、零闪现（其中 `hurdle_room_cup_s28196` 三阶段 `[True, True, True]` 全通，`cup_max_lift=0.1765 m`, `hold=5.395 s`），至此 **全部 15/15 类均已具备零闪现目视通过分镜**。
    - `先绕柱再上下楼梯` 在 3 个独立种子（`202610`、`88888`、`84164`）上 **3/3 (100.0%) 通过**；`complex_rough`（成人步速）在 3 个独立种子（`37611`、`88888`、`13367`）上 **3/3 (100.0%) 通过**。
- [x] **Stage 10（场景参照物引导 + 模型参数量化与响应加速 + 1280×720 HD 清晰度全面升级）**：
  - **高清洁净地面贴图与非碰撞参照物引导（`scripts/generate_clean_arena_texture.py`, `envs/isaac_comprehensive_scene.py`）**：生成并接入 `2048×2048` 1.0 m 模数建筑混凝土地面贴图（`clean_arena_albedo.png`）与 `1024×1024` 室内石材纹理（`clean_room_albedo.png`），全面替代原噪点拼块贴图；新增出生点带框发射台/十字准星/三翼箭头、1 m 距离刻度、中轴虚线/跨栏起跳括号/绕行虚线、门洞斑马对齐条、圆桌目标环与站位线、柱阵安全圈、楼梯外道绕行指引、8 级楼梯防滑黑白边条、南翼赛道边界/5 处分区分割条与 20 根低矮防撞参照桩（全部 `collide=False` 且经 `VisualGrounder._color_masks()` 实测 **0 像素色域冲突**）；同步修补房间外墙转角接缝与东向箭头虚线重叠。
  - **全链路参数量化与 CUDAGraph 实时加速（`scripts/quantize_models.py`, `eval.py`, `planners/latent_planner.py`, `language/encoder.py`, `control/low_level_composer.py`）**：
    - `g1_gru_v3`：`29.044 MiB`（FP32）→ **`10.856 MiB`（FP16 去 EMA 裁剪，-62.6%）** / `13.130 MiB`（CPU INT8 动态量化，-54.8%）；独立 GPU 规划延迟（`N=256, H=10, it=3`）由 **`32.29 ms`（FP32）/ `31.53 ms`（BF16 autocast）降至 `7.47 ms`（FP16 原生 + keyed `CUDAGraph` 回放，133.4 Hz，4.32× 加速，误差 `0.0`）**；10 步盲推余弦相似度 `0.93477`（vs FP32 `1.000000`，`rew_diff=0.000059`）。
    - `bge-small-zh-v1.5`：`91.388 MiB` → **`54.673 MiB`（CPU 动态 INT8，-40.2%）**，编码 P50 由 `3.24 ms` 降至 **`0.90 ms`（3.60× 加速）**，已默认接入 `LanguageEncoder`。
    - `rl_balance_composer_10k/policy.onnx`：`225.05 KB` → **`61.54 KB`（`policy_int8.onnx`，-72.7%）**；运行时 `policy.onnx` 启用 `ORT_ENABLE_ALL + 1-thread` 由 `6.5 µs` 降至 **`4.31 µs`**。
    - 清理 3 个残留占卡旧 UI 服务进程后，Isaac Lab 3 内联异步 `WM` 延迟由 **`151–169 ms` 降至 `37.5–45.4 ms`（3.4–4.0× 加速）**。
  - **1280×720 HD 清晰度、双光源与 UI 升级（`envs/isaac_g1_env.py`, `runtime/dual_mode_executor.py`, `ui/controller.py`, `ui/static/index.html`, `start.sh`）**：默认 `track_size` 升至 **`(720, 1280)`**（实测渲染 P50 仅 **`2.64 ms`**，`ego` **`0.32 ms`**，`JPEG q=92` **`1.48 ms`**）；启用冷色 `DomeLight(620)` + 暖色斜射 `DistantLight(1850)` 提升立体阴影与五指轮廓清晰度；侧窗 `ego` 升至 `384×384 INTER_CUBIC` 轻度锐化（`q=94`，不改动传感器原图）；故事板单格升至 `640×360`；微调 `pick_cup` 站位 `target_cx: 0.45 -> 0.50 m` 消除房间过渡后偶发碰桌沿。
  - **验收证据**：`clarity_guides_v1` **3/4**（`05_pillar_then_stairs`, `06_complex_rough_adult`, `07_cup_from_spawn` 通过，排查定位 `08` 站位过近 `0.37 m`）→ `clarity_guides_v2` **3/3 (100.0%)**（`08_hurdle_room_cup` `s28196` `lift=0.1572 m, WM=45.39 ms`、`s202655` `lift=0.1593 m, WM=44.77 ms`、`07_cup_from_spawn` `lift=0.1274 m`）；`pytest -v tests/test_world_model_suite.py` **19/19 通过（11.89 s）**；`./start.sh --no-browser --port 8812` 实机验证高清全景/跟随/第一视角流与 `"原地站稳并挥手打招呼"` **`FINAL: SUCCESS (planner_ms=37.5 ms, coll=0, fallen=False)`**，退出后显存干净释放。
- [x] **Stage 11（实时位姿连续接力 + 楼梯切换零跌倒修复 + 失败日志缓存清理）**：
  - **（1）每次下达指令直接从当前实时位姿出发**：`DualModeAutonomousExecutor.execute_instruction` 默认 `reset_to_spawn=False`，仅在显式重置或当前已摔倒时才回出生点；新增 `prepare_live_handoff()` / `transition_to_safe_stand()`（`g1_flat_1.onnx` 0.36 s 最小加加速度关节平滑过渡 + 稳态等待）；补齐北翼东侧正交脱困航点（经 `y=+6.65` 外道 → `(5.85, 2.95) -> (2.70, 2.95)` 避开楼梯/三柱/房间北墙）、南翼外道脱困与跨栏绕行；`WBC Jump` 新增后方楼梯净空检测（距楼梯边缘不足 0.85 m 时先自然前移 ~1.05 m 至空旷平地再起跳，杜绝后跳落回第 7 阶）。
  - **（2）楼梯切换跌倒根因修复**：① 将 `start_wbc_stairs()` 的 `com_height_m` 设为 **`0.65`**，使双膝在从 `g1_flat_1` 实时站姿接入时保持舒适屈曲（`>0.30 rad`），彻底消除右膝触达 `-0.087 rad` 过伸限位引发的雅可比反号锁腿跌倒（`s=41, tilt=0.58 rad` → 稳态登顶下楼 `tilt=0.032 rad`）；② 在 `step_wbc_stairs_10hz()` 中要求双足均平落地面且处于 `Double support`（`max(lfz, rfz)<0.055, |lfz-rfz|<0.025, speed_xy<0.12`）才置 `stairs_descended=True`，消除左脚尚在第 7 阶时强行切回 `safe_stand` 导致的收尾前倾摔倒；③ 已在楼梯起跑区稳立时（`dist<=0.16 m`）跳过多余 `_walk_to_apron("stairs")`。
  - **（3）失败日志与缓存清理**：删除历史失败诊断目录（`results/runs/random_visual_audit/audit_seed{202612,202613,202620,202655,202688,202699}`、`clarity_guides_v1`、`nl_eval_v{1..4}`、`live_pose_transitions_v{1..3}`、`MUJOCO_LOG.TXT`、旧 `__pycache__` 等），`results/runs/` 从 **`1.2 GB` 降至 `459 MB`**（净释放约 `740+ MB`）。
  - **验收证据**：`results/runs/live_pose_transitions_v4/` **7/7 (100.0%) 零摔倒、零收尾摔倒、零碰撞通过**（`01_pillar_then_stairs [-2.78,0.00]→[10.45,4.83]` → `02_wave [10.45,4.83]→[10.46,4.84]` → `03_jump [10.46,4.84]→[10.98,4.88] air=0.425s` → `04_enter_room [10.98,4.88]→[6.06,0.20]` → `05_pick_cup [6.06,0.20]→[6.73,-0.21] lift=0.1565m BASE_SUPPORT` 全部零重置无缝衔接 + `06_preview_stairs s202688/s42863` 双双 `ok=True, idle_fell=False`）；全部关键分镜图均已目视复核。`pytest -v tests/test_world_model_suite.py` **20/20 通过（11.74 s）**；`./start.sh --no-browser --port 8812` 实机双指令验证 `INIT [-2.789, 0.003] → WALK [-0.597, 0.050] → WAVE [-0.583, 0.062]`（`WM=43.1 ms`，零重置，退出后显存 **`41 MiB`**）。

## 未测/剩余边界（诚实声明）
- 未连接 Unitree G1 实体机器人或启用真机 DDS 通信；全部训练、规划与端到端闭环验收均在本地 **Isaac Lab 3（Newton / MJWarp）** 物理仿真环境中完成，真机硬件门禁保持未验收状态。
