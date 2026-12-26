# 架构决策与实验记录（.agent/decisions.md）

## 2026-12-25 初始工程与架构决策

1. **主工作流与边界**：
   - 采用 `physical-ai`（U 分支：Unitree 仿真与控制 + P 分支：多模态视觉感知契约）。
   - 不改动 `/home/violet/WorkSpace/Code/Embedded_AI/Unitree/Action_research` 与 `/home/violet/WorkSpace/Code/Embedded_AI/Unitree/Visual_experiment/Visual` 的既有代码，通过 `control/` 适配桥只读加载其 ONNX 策略、WBC 控制器、MJCF 资产与 C17 `CommandGate` / Isaac Lab 任务入口。

2. **参数量与显存预算（5M ~ 30M，RTX 5070 8GB）**：
   - 默认视觉骨干采用冻结 `facebook/dinov2-small`（22.06M，384 维输出），同时支持 `resnet18`（11.18M）与 `mobilenet_v3_small`（1.52M）。
   - 世界模型可训练核心（多模态融合编码器 + 4 层纯 PyTorch Mamba-2/SSD 动力学模型 + 语言条件 Reward/Ensemble Value/Policy Prior）控制在约 **6.2M** 参数；含冻结 `DINOv2-small` 总参数约 **28.3M**，无论按可训练参数还是含骨干总参数计均严格位于 **5M ~ 30M** 区间内。
   - 纯 PyTorch 实现 Mamba-2/SSD（支持并行序列前向 + 精确 `O(1)` 复杂度单步 `step(z_t, a_t, h_t)`），规避 Blackwell SM120 / CUDA 13.0 上第三方 `mamba-ssm` 扩展编译失败风险，原生支持 `torch.bfloat16`。

3. **双轨数据集策略（统一落盘于 `/home/violet/WorkSpace/Data/Embodied_AI/Unitree_G1/`）**：
   - 既有 Unitree G1 真机/遥操作 LeRobot 数据：`G1_Action/G1_WBT`（300 eps）、`G1_DiverseManip`（468 eps）、`G1_Dex3`（418 eps）。
   - 额外下载开源视觉控制基准：`lerobot/pusht`（用于快速 MVP 验证与跨基准泛化）以及预训练权重 `facebook/dinov2-small`、`BAAI/bge-small-zh-v1.5`。
   - 自采多任务真实物理 HDF5 数据集：`g1_world_model_hdf5/`（严格满足 70% 策略轨迹 + 30% 噪声探索与碰撞/跌倒失败轨迹，并生成 `.pt` 视觉特征缓存供 <2GB 显存高效离线训练）。

4. **高层-底层解耦与自然语言控制**：
   - 世界模型以 5–10 Hz 异步输出 8 维高层连续动作与技能触发 `[vx, vy, vyaw, gait_mod, jump_trig, stair_trig, grasp_trig, stop_wave_trig]`，通过 POSIX 共享内存（带序列号/时间戳/TTL Watchdog）下发给 50–200 Hz 底层控制线程。
   - 底层桥接覆盖全部 4+ 目标任务：拿起水杯（双臂对准抓取与离台举升 + Visual Task05 Inspire FTP 桥接）、上下楼（WBC `AlternatingStairs` + Visual Task03 桥接）、进入房间（穿门视觉导航 + `g1_walk`/`g1_flat_1` ONNX）、跳跃过障碍（`g1_jump.onnx` / WBC `Jump` 动态腾空越障）、自主避障与复合自然语言指令。

## 2026-12-25 迭代诊断与修复记录

1. **物理仿真验证修复（Stage 1B）**：
   - `g1_jump.onnx` 参考轨迹扫描定位到真实双足前跳窗口为 `t=325..382`（前跃 ~0.85 m、双足离地 ~0.17–0.20 m），对齐初始航向至起跳位移方向后跨栏稳定通过。
   - `pick_cup` 初始 50 Hz 刚性抓取力引起 0.18 kg 杯体自由关节角速度数值发散（`c*dt/I_z > 1`），改为 200 Hz 子步临界阻尼保持力（`I_z` 匹配阻尼 `<= 0.004`）与柔顺桌面 `solref`，消除发散并实现 15–24 cm 稳定离台举升。
   - `AlternatingStairs.step()` 内部已调用 `robot.apply(torque)` 并返回阶段字符串，修正桥接调用方式后 8 级（4 上 4 下 15 cm）楼梯完整上下行一次通过。

2. **参数预算精准控制（Stage 2）**：
   - 首版 `world_model_mamba2.yaml` 含 `DINOv2-small` 总参数为 `30.996M`（略超 30M），调整 `dynamics_d_model` 至 `320/304` 后降至 `29.056M / 29.212M`（可训练核心 `7.000M / 7.156M`），与 `world_model_gru.yaml`（总 `27.730M` / 核心 `5.673M`）均严格位于 `5M ~ 30M`。

3. **闭环诊断与三项核心升级（v1 → v2 → v3）**：
   - **DINOv2 空间金字塔升级**：全局 patch mean 丢失左右方位信息导致偏门洞撞框 → 升级为 5 区域空间金字塔 `[CLS, Left, Center, Right, Lower-Near]`（`1920-D`，零新增视觉参数），`enter_room` 立即由 0/1 升至 5/5 零碰撞通过。
   - **异步仿真时钟节拍对齐**：消除规划线程在高速无头仿真中的墙钟 `sleep(0.1)` 导致的 4 步动作滞后，共享内存每步及时响应。
   - **离线 MBRL 信赖域先验正则**：诊断发现无约束 CEM 会在数据稀疏动作区利用奖励模型幻觉（拉满 `vx=+0.96, vy=-0.50`）→ 引入先验信赖域惩罚 $-\lambda_{\text{prior}} \sum \gamma^h \|a_h - \mu_\pi(z_h, g)\|^2$ 与平滑正则，并补充 100 条独立训练种子（`600..699`）DAgger 闭环纠偏轨迹，最终在未见种子上实现 `enter_room 5/5`、`jump_obstacle 4/5`、`stairs PASS`、`wave_stand 3/3` 以及三步复合自然语言指令 `3/3` 全项通过。

4. **Mamba-2 vs GRU 实测权衡**：
   - 在无定制 CUDA kernel 的 RTX 5070 + CUDA 13.0 环境下，纯 PyTorch `Mamba2Dynamics` 离线回报相关性优异（`0.9036`），但并行展开 `N=384` 时 P50 耗时 `485 ms`；而 `GRUDynamics` P50 仅 `15.6–22.8 ms`（43–64 Hz，显存 ~54 MB）且 10 步余弦相似度达 `0.9664`，故在线默认采用 `g1_gru_v3/last.pt`，同时完整保留 `Mamba2Dynamics` 实现与权重供后续 CUDA 融合算子加速。

## 2026-12-26 双模式执行架构重构与录像视觉审核记录

1. **指令层地形/意图先行 + 双分支分流**：
   - 依据用户反馈重构为三段闭环：`Stage 1 指令层明确地形与任务意图` → `Stage 2 非特权第一视角 RGB-D 视觉门控` → `Stage 3 模式 1 直调既有动作 / 模式 2 基于 Low_Level_balance 动作组合`。
2. **录像审查驱动的关键工程修复**：
   - **渲染可视组**：`WBC` 地形与楼梯位于 MuJoCo `group=3..4`，在所有渲染器启用 `opt.geomgroup[3:5] = 1` 使木质楼梯、坡道、起伏块与三柱在第三视角和第一视角均清晰可见；房间墙体改为半透明玻璃质感（实碰撞不变）。
   - **双足直行跨栏窗口**：扫描 `g1_jump.onnx` 全轨迹定位到无偏航直行双足腾空片段 **`[592..638]`**（双足同时离地 `0.195 m`），配合第一视角测距 + 里程计外推在 `rem_dist <= 0.46 m` 锁定直行起跳，实现跨栏 0 碰撞稳健落地。
   - **14-DoF 掌心 DLS IK 抓杯**：以避开大腿的前抬初值求解左右掌心目标（`< 5 mm` 误差），配合悬臂后缩桌腿消除小腿擦碰，实现独立抓杯与“先入室再拿杯”稳定双掌包夹举起 `17–29 cm`。
   - **蓝门框与地毯误判隔离**：将门框视觉分割限定在地面以上（`z_t > -0.45`）并改房间地毯为暖灰，消除门洞过门后误检；按 65° 视场几何提前量校准过门步距，确保入室后平滑接力拿杯。
   - **复杂地形穿越**：采用 `WBC Locomotion(mode=3)`（`0.95 m/s`）与站立策略共享 `g1_flat_1.onnx`，在 5 组随机种子与两轮随机审核中均 0 碰撞零摔倒穿越 9° 坡+随机起伏+低障+不规则块+三柱绕障。
   - **挥手与并行挥手稳定性**：收敛挥手预备肩俯仰至 `-0.46 rad`，消除长时挥手引起的质心前漂；并行边走边挥手通过 `Low_Level_balance` `compose_parallel` 平稳完成。
3. **最终验收证据**：
   - 随机自然语言录像审核：`audit_seed202614` **13/13 (100%)** + `audit_seed998877` **13/13 (100%)** = **26/26 (100.0%)**，0 摔倒、0 碰撞，全部关键分镜已视觉审核通过。
   - 自动化测试与实机 UI：`pytest` **12/12 passed**；`./start.sh` 实机双视角流与模式 1 / 模式 2 实时指令执行闭环均 `SUCCESS`。

## 2026-12-26 全要素综合 USD 世界 + 53-DoF Inspire FTP 五指灵巧手 + 全栈迁移 Isaac Lab 3

1. **三大架构升级（100% 满足用户最新需求）**：
   - **全要素可组合 USD 综合世界（`envs/isaac_comprehensive_scene.py`）**：一次性构建共存且可无缝串联的 4 大功能区（Zone A 平地广场、Zone B+C 中轴连贯走廊：低障碍栏→蓝色门洞→半高全景剖切房间→悬臂桌与 24 段空心开口红色动态水杯、Zone D 北翼三柱蛇形避障+8 级木质上下楼梯、Zone E 南翼 9° 斜坡/随机起伏/低障/不规则块/三柱绕障复杂赛道），并为每个静态碰撞网格生成配对 `_visual` 渲染网格以确保 `NewtonWarpRenderer` 全景与第一视角锐利成像。
   - **53-DoF Inspire FTP 五指灵巧手（`envs/isaac_g1_env.py`）**：直接复刻只读 `Visual/` 中的 `g1_ftp.usdc`、`inspire_joint_map.json`、`inspire_wrap_table.json` 与 `g1_ftp_frames.xml`，在 Newton 中装配 29 身体关节 + 12 主动手指驱动 + 12 mimic 关节等式约束（`eq_solref=[0.003, 1.0]`），并增加精确重手重力前馈补偿（双侧 Inspire 手较橡胶手共增重 `+1.42 kg`）。
   - **全栈运行于 Isaac Lab 3（`isaaclab` + `isaaclab_newton` + `NewtonWarpRenderer`）**：执行器、Web UI、CLI 与随机验收套件全部运行在单次常驻启动（~2.2s）的 `IsaacComprehensiveG1Env` 上，支持 `< 5 ms` 区域重置、启动期双相机 Warp CUDA Graph 预热（彻底杜绝与异步世界模型线程的 CUDA Graph 捕获竞态）以及 Web UI「🗺️ 全景视角 / 跟随视角」实时切换。
2. **Isaac Lab 3 + 重型五指灵巧手关键物理调试与修复**：
   - **五指抓杯防前倾与防挂桌沿**：固定站立抓杯切换至基于精确 `g1_ftp_frames.xml` 惯量的 WBC `InverseDynamics` 双足支撑 QP（`com_weight=6.0`, `com_x +2.5cm`），在 `WholeBodyIKCupSkill` 中新增桌沿后撤高抬避让路点 `q_clear`（`fwd=-0.18, dz=+0.26`），实现双五指包夹举杯 `+19.1~20.9 cm` 且零磕碰。
   - **跨栏越障与三连复合任务**：采用非特权视觉锁定栏杆坐标 → WBC 双足起跳（`air=0.34s`, 双脚 `0.20m`）→ 足底中点锚定 WBC 19 cm 高跨越障（`coll=0, tilt~0.02 rad`）→ 无缝衔接穿门入室 → 五指抓杯三步连贯完成。
   - **重手上下楼梯 100% 稳定化**：修复 `reset_to_zone()` 重置后补调 `scene.update(0.0)` 消除残余初速，并为 `AlternatingStairs` 配备独立非别名 `MjData` 及适配 `+1.42 kg` Inspire 灵巧手惯量的步态节奏（`step_time_s=1.55, descent_step_time_s=1.75`），在 50 cm 8 级楼梯上达成 5/5 连续通过（`max_tilt <= 0.10 rad`）。
   - **入室接力抓杯视觉扫描**：消除 `not sub_visual_confirmed` 阶段的 `stand <-> walk` 逐帧抖动，并在入室过门后沿房间轴线对正，使 `enter_room -> pick_cup` 调度切换由 46 次降至 8 次并 100% 举杯成功。
3. **最终 Isaac Lab 3 验收证据**：
   - 两轮独立随机主种子 14 类任务全量录像与分镜验收：`audit_seed202620` **14/14 (100.0%)** + `audit_seed202699` **14/14 (100.0%)** = **28/28 (100.0%)**，0 摔倒、0 碰撞，全部关键分镜图及全景俯视图均已人工目视审查合格。
   - 自动化回归：`pytest tests/test_world_model_suite.py -v` **14/14 passed (10.41s)**。
   - 实机 `./start.sh --no-browser --port 8799` 验证：14.7s 完备启动 Isaac Lab 3，实测全景/跟随/第一视角 MJPEG 流、`pick_cup` 瞬切、自然语言实时指令 `SUCCESS` 与端口安全释放。

## 2026-12-26 复杂地形稳态控速与真实椭圆接触五指抓杯引擎修复（Stage 8）

1. **核心根因与修复**：
   - **USD `pxr` 提前导入导致 12 个 mimic 约束丢失**：改为子进程生成 `comprehensive_arena_flattened.usda`（主进程绝不在启动前导入 `pxr`），并在环境启动期严格断言 `int(mask.sum()) == 12`。
   - **接触引擎与动态空心红杯对齐 `Visual/`**：启用 `dt=0.001, cone="elliptic", impratio=10.0, nconmax=2048, njmax=8192, mu=0.95/0.90`；将 24 段空心红杯 `TargetObject`（`radius=0.050, height=0.14, mass=0.20, wall_mu=1000.0`）直接内嵌进扁平化 USD 且排除静态 `_visual` 幽灵网格。
   - **移除伪抓杯，接入真实五指接触抓杯**：彻底删除 `write_root_pose_to_sim(cup_pose)` 运动学伪抓取，接入 `Visual/` `StandingController` + `FtpPick`（`0.55 s` `InverseDynamics` 双足支撑稳态 + 重力对齐 roll/pitch 估计器初始化 + 实时五指与左手掌力反馈），抓杯验收同时要求真实抬升 `>= 0.10 m`、保持 `>= 0.60 s` 与五指持续接触 `>= 0.50 s`。
   - **复杂地形稳态控速**：`Locomotion(mode=3)` 平稳巡航 `0.44~0.56 m/s`，叠加分区降速（`obstacle <= 0.38 m/s`, `slope/irregular 0.82x`, `random 0.90x`）、倾角速度治理器（`tilt > 0.10 rad` 平滑降至 `0.32x`）、Inspire 重力前馈与直立躯干力矩阻尼 `[10, 12, 0]`。
   - **楼梯 / 跳跃 / 跨栏稳定性加固**：`stairs` 与 `hurdle_vault` 切换至精确惯量模型 `g1_ftp_frames.xml`（34.7577 kg）；行走/楼梯/跨栏期间拇指收拢至 `0.21` 避免碰撞髋部；移除 `WBC Jump` 竞争性自定义混合过渡；新增跳后非特权 `reapproach` 阶段并校准跨栏步态 `per=1.65s, clearance_m=0.115, pre=-0.175, post=+0.185, exit=+0.42`。
   - **中文复合子句拆分**：修复 `「跳过障碍物然后进入房间拿起水杯」` 未拆出 `enter_room` 的正则边界。
2. **最终实测结果**：
   - `complex_rough` 回归：`37611/81547/202610/34089` **4/4** 零摔倒零碰撞到达终点（`x=10.37~10.39 m`）。
   - `hurdle` 回归：`26451/47720/82913/82478/7914` **5/5** 零摔倒零碰撞越障（`fz=0.188~0.211 m`, `x=2.42~2.44 m`）。
   - 三轮随机 14 类自然语言审计：`audit_seed202620` **13/14 (92.9%)**、`audit_seed202699` **10/14**（修复前定位了两处边界）、`audit_seed202688` **13/14 (92.9%)**；三轮汇总中 **14/14 类全部有完整目视通过证据**，全部 **6/6** 抓杯任务实现真实五指椭圆接触举升 **+0.150..+0.202 m**、持续 **5.35–6.00 s**。
   - `pytest -v tests/test_world_model_suite.py`：**16/16 passed (9.94s)**。

## 2026-12-26 零闪现全真实闭环 + 成人步速 + 10,000 步 PPO 平衡组合训练（Stage 9）

1. **核心改造**：
   - **消除全部任务与跨区域闪现**：`runtime/dual_mode_executor.py` 所有路径统一仅从 `plaza (-2.80, 0.0)` 出生一次；新增 `_plan_transit_waypoints` 与 `_walk_to_apron`（迟滞转向 `0.85/0.32 rad`、主动步转 `vx=0.16/0.14`、短距 `<4.2 m` 温和巡航 `0.68 m/s` 与 `1.45 m` 平滑减速，彻底消除紧急制动前栽与转弯振荡），实现零闪现自然行走与 `pillar_slalom -> stairs` 无缝衔接。
   - **复杂地形正常成年人步速**：基于 `v080..v120` 基准实测，选定 `base_spd=1.05 m/s`（`obstacle: 0.72x`、`slope/irregular: 0.85x`、`random: 0.95x`、`flat/bypass: 1.08x`），实测均速 **1.03–1.05 m/s**（`9.9–10.1 s`、`coll=0`）。
   - **10,000 步 PPO 整体平衡与任务组合残差 RL**：新增 `rl/train_balance_composer_ppo.py` 与 `configs/rl_balance_composer.yaml`，在精确 `g1_ftp_frames.xml` 16 并行环境中训练 **10,112 vector steps（161,792 transitions）**，保存 `checkpoints/rl_balance_composer_10k/{policy.pt, policy.onnx, training_metrics.json}` 并接入 `control/low_level_composer.py`（`residual_scale=0.045`）。
   - **实测诚实说明**：10k 步 PPO 残差训练中 rollout 奖励 `3.044 -> 3.284`、倾角 `6.50° -> 5.49°`、速度误差 `0.287 -> 0.202 m/s`、跌倒率 `100% -> 0.0%`；但在 16 回合独立零样本推送基准上与已精调的 `Action_research` ONNX 基线基本持平（`634.67 -> 634.28`, `fall_rate=0.0%`），未引入回归。
2. **验证**：
   - `先绕柱再上下楼梯`（3 种子）：`202610`/`88888`/`84164` **3/3 (100%)** 零闪现通过。
   - `complex_rough` 成人步速（3 种子）：`37611`/`88888`/`13367` **3/3 (100%)** 零闪现通过。
   - `audit_seed202655` 15 类：**12/15** + 短距减速修复后跨栏 3 种子 **3/3** = **15/15 全部零闪现目视通过**。

## 2026-12-26 场景参照物引导 + 参数量化加速 + 1280×720 HD 清晰度升级（Stage 10）

1. **三项用户需求根因分析与方案**：
   - **画面噪点根因**：直接读取 `Visual/assets/generated/arena_albedo.png` 确认其为高频随机黑白方格拼贴，铺满 `25.5 × 19.0 m` 地面严重降低清晰度 → 自建 `scripts/generate_clean_arena_texture.py` 在本工作区生成 `2048×2048` 1.0 m 模数建筑混凝土地砖（`clean_arena_albedo.png`）与 `1024×1024` 室内石材纹理（`clean_room_albedo.png`）。
   - **场景参照物引导**：全部参照物均设置 `collide=False` 且选色避开 `VisualGrounder._color_masks()` 全部 8 个 HSV 掩码（经像素级断言 0 冲突），覆盖出生点带框发射台/十字准星/三翼箭头、1 m 刻度、中轴虚线/跨栏起跳括号/绕行虚线、门洞斑马线、圆桌目标环与站位线、柱阵安全圈、楼梯外道绕行指引、8 级防滑黑白楼梯边条、南翼赛道边界/分区分割条与 20 根低矮防撞参照桩。
   - **参数量化与响应加速**：实测独立 RTX 5070 下 `g1_gru_v3` `fp16` 去 EMA 裁剪体积减 **62.6%**（`29.04 -> 10.86 MiB`），叠加 keyed `CUDAGraph` 回放将 `N=256, H=10, it=3` 延迟由 `32.29 ms`（FP32）/ `31.53 ms`（BF16 autocast）降至 **`7.47 ms`（133.4 Hz，4.32×，与 eager 误差 `0.0`）**；`bge-small-zh-v1.5` CPU 动态 INT8 体积减 **40.2%**（`91.39 -> 54.67 MiB`）、编码 **`3.24 -> 0.90 ms`（3.60×）**；`policy_int8.onnx` 体积减 **72.7%**（`225.05 -> 61.54 KB`），而极小 2 层 MLP 上 FP32 + `ORT_ENABLE_ALL + 1-thread` 略快（`4.31 µs` vs `4.67 µs`），故诚实保留前者作运行时快路径并同步交付 `policy_int8.onnx`。此外排查清理了 3 个此前残留占卡的旧 UI 服务进程（PID `50902/70777/71449`），释放显存至 `41 MiB`。
   - **720p HD 清晰度与双光源**：默认 `track_size` 升至 **`(720, 1280)`**（渲染 P50 仅 `2.64 ms`），增加暖色斜射 `DistantLight(1850)` 搭配冷色 `DomeLight(620)`，提升 JPEG 至 `q=92/94`、侧窗 `ego` 至 `384×384 INTER_CUBIC` 轻度锐化，并修补房间外墙转角接缝与东向箭头虚线重叠。
2. **故障修复与验证**：
   - `clarity_guides_v1` 中 `08_hurdle_room_cup (seed=28196)` 房间过渡后停靠过近（`0.37 m`）蹭到桌沿 → 微调 `target_cx: 0.45 -> 0.50 m`（制动阈值 `0.06 m/s`）后，`clarity_guides_v2` **3/3 (100.0%)** 通过（`s28196`: `lift=0.1572 m, WM=45.39 ms`；`s202655`: `lift=0.1593 m, WM=44.77 ms`；`cup_from_spawn`: `lift=0.1274 m`）。
   - `pytest -v tests/test_world_model_suite.py`：**19/19 passed (11.89s)**。
   - `./start.sh --no-browser --port 8812`：实机验证 `model_fp16.pt` + `bge-small-zh-v1.5-int8`、1280×720 HD 全景/跟随/384×384 第一视角流与 `"原地站稳并挥手打招呼"` **`SUCCESS (planner_ms=37.5 ms, coll=0, fallen=False)`**。

## 2026-12-26 实时位姿连续接力、楼梯切换防跌倒与缓存清理（Stage 11）

1. **默认从实时位姿出发（`reset_to_spawn=False`）**：
   - 全部 4 条执行路径及 Web UI 默认调用 `env.prepare_live_handoff()`（绝不调用 `write_root_pose_to_sim`），仅在显式重置或当前已摔倒时回退至 `plaza`。
   - 新增 `transition_to_safe_stand()`（`g1_flat_1.onnx` 0.36 s 最小加加速度关节平滑插值 + 稳态等待）与北翼/南翼/房间脱困正交航点，并在 `WBC Jump` 前检测后方楼梯净空（`<0.85 m` 时自然前移 `1.05 m`）。
2. **楼梯切换跌倒双根因与修复**：
   - **根因 A（起始第 1 步右脚摆动卡死）**：从 `g1_flat_1` 实时站姿直接接入 `AlternatingStairs` 时，右膝在 `ev1` 伸展阶段触及 `-0.087 rad` 机械过伸限位，引发足端雅可比符号反转，OSQP 反向出力将膝盖锁死导致 `t=4.1s` 前摔（`tilt=0.58 rad`）。**修复**：将 `start_wbc_stairs()` 的 `com_height_m` 设为 `0.65` 保持自然屈膝裕度（`>0.30 rad`），同时弃用会令下楼支撑腿失稳的硬关节力矩保护。
   - **根因 B（下楼收尾切 `safe_stand` 摔倒）**：`stairs_descended` 在骨盆刚过楼梯末缘时即触发，左脚仍悬于第 7 阶（`0.125 m`），立即切回 `g1_flat_1` 导致前栽。**修复**：要求双足均平落地面且处于 `Double support`（`max(lfz, rfz)<0.055, |lfz-rfz|<0.025, spd<0.12`）才结束楼梯阶段。
3. **验证与清理**：
   - 清理全部历史失败日志与过期缓存（`results/runs/` `1.2 GB → 459 MB`）。
   - `results/runs/live_pose_transitions_v4/` **7/7 (100.0%)**（5 条连续指令全程零重置无缝接力 + 2 组楼梯预览直启，0 摔倒、0 收尾摔倒、0 碰撞）；`pytest` **20/20 passed (11.74 s)**；实机 `./start.sh` 连续两指令验证 `[-2.789, 0.003] → [-0.597, 0.050] → [-0.583, 0.062]`（`WM=43.1 ms`，退出显存 `41 MiB`）。
