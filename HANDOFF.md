# HANDOFF.md — 当前动态交接状态

> **最后更新**：2026-12-24
> **适用对象**：接手本项目的下一个 Agent（如 T3 Code / Codex）或开发者。本文件已彻底剔除早期废弃尝试（`EXP-001 v1/v2`、`100Hz Euler`、旧掌根初态等），**仅保留当前最终生效的配置、实测结果、文件清单、踩坑红线与待办动作**。长期规则与环境路径见 [`AGENTS.md`](./AGENTS.md)，完整总控技术路线与历史数据见 [`docs/XHAND_RIGHT_REORIENT_RL_MASTER.md`](./docs/XHAND_RIGHT_REORIENT_RL_MASTER.md)（V2.3）。

---

## 1. 项目目标、两阶段路线与当前进度

- **最终目标**：基于 RobotEra **XHAND 1 右手（12-DOF）** 在 `mjlab`（MuJoCo Warp）上完成掌内转方块（Cube Reorient）RL 训练与 Sim2Real 实机部署，并在纯 RL 全链路闭环后叠加人类遥操轨迹 RL（AMP / Residual Tracking）与 5×3 指尖触觉。
- **锁定执行节奏（ADR-010，严格串行）**：
  - **Phase 1（M0 → M6）**：先跑通**纯 RL 从仿真到真机的完整闭环**（盲转 → 全 $SO(3)$ Reorient → Sim2Sim/ONNX Parity → Gemini 335 视觉闭环实机验收），立住干净的纯 RL 对比基线。
  - **Phase 2（M7 → M9）**：复用 M6 已标定的 Gemini 335 视觉追踪 + MORLA `Quest 3 + CausalGeoRT/DexPilot` 遥操，一步到位采集完整手物配对 `clip.npz`，依次开展 **M7 AMP + Demo-RSI**、**M8 Residual Tracking RL（`wuji-mjlab/pen_spin` 范式）** 与 **M9 5×3 指尖触觉抗遮挡融合**。

| 阶段 | 期别 | 名称 | 当前状态 | 关键结果摘要 |
| :-: | :-: | :--- | :-: | :--- |
| **M0** | Phase 1 | 双端环境与硬件实测 | ✅ 完成 | Robot RS485 `send_command+read_state(False)` = `10.20 ms`（50Hz `0/150` 超时）；`haining14` GPU 2 8192 并行 `103.9k` 50Hz steps/s |
| **M1** | Phase 1 | XHand 右手 RL 资产重构 | ✅ 完成 | `model.xml`（19 硬胶囊 + 7 触觉垫 + 掌心凸包 + 12 site），指尖中位贴合 `0.71 mm`，锁定 `58 mm / 60 g` 方块 |
| **M2** | Phase 1 | 真机执行器 System ID | ✅ 完成 | 锁定 `mode=3, kp=130, ki=0, kd=120, 500 mA`、`delay=20 ms`（1 拍），留出 RMSE `10.56 mrad`（500Hz），已回写 `model.xml` |
| **M3** | Phase 1 | 纯 RL 任务 v0：单轴 Z 掌内盲转 | 🟡 **收尾中** | `EXP-001 v3` ONNX (`1.19e-6`) + CPU Sim2Sim (`6.26–6.30 圈/20 s`) + **首次真机 1+5 轮 50Hz 闭环完成（5000 拍 0 超时、0.92–0.97 Hz 步态）**；实机定位 `PIT-013/014`（拇指台阶+凹槽卡魔方棱角→`J01 2A` 弹腕空转）；已备妥 `58 mm R3.0` 方块 STL 与 A4 贴纸，待复测 `DEPLOY-002`、消融与手写 PPO |
| **M4** | Phase 1 | 纯 RL 任务 v1：全 $SO(3)$ Reorient | ⬜ 待启动 | 45D GRU Actor + Privileged Critic + 动态目标 + 外力冲击课程 + 拇指高载/卡滞抑制 |
| **M5** | Phase 1 | Sim2Sim 与 Deploy Parity 审计 | ⬜ 待启动 | CPU 500Hz + `policy.onnx`（含 GRU 状态）+ 独立 NumPy 500 帧 `< 1e-4` 校验 |
| **M6** | Phase 1 | Gemini 335 视觉闭环 & 真机验收 | ⬜ 待启动 | 58 mm 方块 STL 与 1:1 A4 贴纸/`cube_tags.json` 已提前生成；待贴码标定 + Gemini 335 接入 + 连续 ≥5 次翻面验收 |
| **M7–M9** | Phase 2 | 人类遥操轨迹 RL & 触觉进阶 | ⬜ 规划中 | M7 配对采数 + AMP → M8 Residual Tracking RL → M9 5×3 触觉抗遮挡 |

---

## 2. 当前最终拍板的设计决策与生效核心参数

### 2.1 资产与真机标定参数（M1 + M2 锁定）
- **资产源（ADR-001/006）**：以 MORLA `xhand_nero_description.urdf` 右手子树 + 本地 STL 为唯一运动学/视觉真理源，由 `scripts/build_xhand_right_rl_mjcf.py` 生成 `assets/robots/xhand_right/model.xml`（24 视觉 STL `group=2`；19 硬胶囊 + 7 触觉垫 + 1 掌心凸包 `group=3, condim=4, solref="0.02 1.5", priority="1"`；12 sites `group=4`；7 组显式手掌↔近端指根 `<exclude>`；总质量 `1.1014 kg`）。
- **实物方块与贴纸规格（ADR-005/007，制作文件已就绪）**：
  - 3D 打印文件：`assets/objects/cube/xhand_cube_58mm_r3.stl`（`58.0 mm` 边长、`R 3.0 mm` 圆角、`52.0 mm` 纯平面、`Euler=2` 封闭流形；Bambu P1S + PLA 3 墙 + 顶底 5 层 + **Gyroid 13–15%** ≈ **`60 g`**）。
  - 贴纸文件：`assets/objects/cube/tags/xhand_reorient_tags_A4_1to1.pdf` + `cube_tags.json`（6 张 `51×51 mm` 整面贴纸，每面 4 枚 `13.5 mm` `DICT_4X4_50` 十字偏心 `16.5 mm` IDs `0–23` + 支架 `tag36h11 ID=0` `50/40 mm`，已通过 OpenCV `0.001 mm` 检码与 `solvePnP` 零误差验收）。
- **锁定真机伺服档位（ADR-009，`SYSID-003`）**：`mode=3, kp=130, ki=0, kd=120, tor_max=500`；闭环传输延迟 **`20.0 ms`**（1 拍 @ 50 Hz）；实测 12 关节动力学已写入 `xhand_right_constants.py` 的 `SYSID_ACTUATOR_PARAMS`（`J03 index_bend_joint` 动作层硬钳 `<= +0.20 rad`）。

### 2.2 M3 `XHandRight-BlindSpinZ-50Hz` 生效配置（`EXP-001 v3` 锁定）
- **物理与控制（ADR-012）**：`timestep = 0.005 s`, `integrator = "implicitfast"`, `iterations = 10`, `ls_iterations = 20`, `decimation = 4`（**200 Hz 物理 / 50 Hz 策略**），`episode_length_s = 20.0`（1000 步），`nconmax = 64`, `njmax = 256`。
- **初态几何（`cup_2` 指尖杯）**：
  - `REORIENT_DEFAULT_JOINT_POS`：拇指 `(1.25, 0.35, 0.35)`、食指 `(0.05, 0.62, 0.75)`、中指 `(0.58, 0.72)`、无名指 `(0.62, 0.75)`、小指 `(0.70, 0.80)`；
  - 方块生成坐标：`DEFAULT_CUBE_SPAWN_IN_PALM = (0.100, 0.005, 0.115)`（世界 `(0.115, -0.005, 0.350)`），`t0Pen = 0.00 mm`。
- **观测空间**：
  - **Actor (`policy`, 36D, `history_length=1`)**：`noisy_joint_angles(12, ±0.04)` + `qpos_error(12)` + `action_history(12)` → 1 层 `GRU(256)`。
  - **Critic (`critic`, 103D)**：无噪本体 36D + `true_joint_pos(12)` + `true_joint_vel(12)` + 掌心系 5 指尖 `(15)` + 方块 pos/rot6d/linvel/angvel `(15)` + `cage_counter(1)` + DR 缩放比 `(6)` + 手掌 rot6d `(6)`。
- **动作空间**：`JointPositionOffsetEMADelayActionCfg`（`action_scale=0.75`、`ema_alpha=0.3`、`warmup_time_s=0.4`、`delay_steps_range=(1, 2)` 训练 / `(1, 1)` 评测、`J03 <= 0.20`）。
- **奖励表（`src/xhand_reorient/tasks/blind_spin/env_cfg.py`）**：

| 奖励项 | 权重 | 关键参数 / 作用 |
| :--- | :-: | :--- |
| `angvel_z` | **`+25.0`** | 掌心法向角速度，`clip=[-2.0, +2.5]` rad/s |
| `off_axis_angvel` | `-0.3` | 非旋转轴角速度平方惩罚（`max_sq=25.0`） |
| `cube_linvel` | `-4.0` | 掌心系方块线速度平方惩罚（`max_sq=4.0`） |
| `palm_detach` | `+1.0` | 远端指尖触块且掌心不触块奖励 |
| `cage_escape` | **`-50.0`** | 包络出界计数（`margin=0.015, up_margin=0.035, max_outside_steps=25, drop_scale=4.0`），掉块终止 |
| `torque` | `-0.3` | 归一化力矩平方和惩罚 |
| `action_hf` | `-5.0` | 高频 Jerk（二阶动作差分）惩罚 |
| `finger_collision` | `-0.5` | 非法指间自碰撞惩罚 |
| `hand_pose` | `-0.05` | 相对 `cup_2` 初态偏离正则 |
| `tip_slide` | `0.0` | 预留项（关闭） |

- **DR & PPO**：14 项 M2 中心 Startup DR + 温和 Reset DR（盲转期故意关闭随机速度踢击）；Actor `GRU(256)+MLP(512,256,128) ELU` + `HeteroscedasticGaussianDistribution(init_std=0.45, std_range=(0.10, 0.80))`，Critic `MLP(512,256,128) ELU`，`num_envs=4096, T=48, gamma=0.995, lam=0.95, lr=3e-4 adaptive (kl=0.01), entropy=0.0005, max_iter=1000`。

### 2.3 当前已验收基线与首次真机实测结果（`EXP-001 v3` & `DEPLOY-001`）
- **远端 Checkpoint**：`haining14:~/xhand-reorient-mjlab/logs/rsl_rl/xhand_blind_spin/2026-12-23_19-36-51_EXP001_BlindSpinZ_v3/model_999.pt`
- **已导出部署模型包**：`data/eval/exp001/{blind_spin_v3.onnx, blind_spin_v3_weights.npz, blind_spin_v3_meta.json}`（已同步至 `xhand-robot:~/xhand_deploy/data/eval/exp001/`）

| 验证层级 | 关键实测指标 | 状态 |
| :--- | :--- | :-: |
| **GPU 训练 / 名义 / 全 DR**（64 env, 20 s） | 训练 `MeanRew=+621.2 (std=0.14)`；名义 `90.6%` 存活 / **`5.44 圈`** / `Sat 0.79%`；全 DR `78.1%` / **`4.25 圈`** | ✅ PASS |
| **独立 CPU 500Hz `implicitfast` Sim2Sim** | PyTorch **`6.251 圈`**；部署控制器 ONNX **`6.256 圈`**；纯 NumPy **`6.267–6.301 圈`**（`1000/1000` 步，0 掉落） | ✅ PASS |
| **500 步 GRU 序列数值 Parity** | `max\|PyTorch-ONNX\| = 1.19e-6`，`max\|PyTorch-NumPy\| = 4.92e-7`，真机 `p50 = 0.109 ms / p95 = 0.139 ms` | ✅ PASS |
| **真机 `DEPLOY-001a`（空手 10 s）** | `500/500` 拍、`0` 报错、`0` 限幅、`cur_sat=0.38%`、`tipMaxT=27°C`，空手 2 s 后自发停摆 | ✅ PASS |
| **真机 `DEPLOY-001b`（魔方 5×20 s）** | **5000/5000 拍 `0` 超时**（`dt_max=20.62–20.78 ms`、`inf_p95=0.34–0.37 ms`），跑出 **`0.92–0.97 Hz` 同形步态**；**暴露物理卡角问题（`PIT-013/014`）**：拇指硅胶下沿台阶+铰链凹槽钩挂魔方锐棱→`J01` 飙至 `1741–2000 mA` 脱扣弹向手腕，随后四指够不到并在原地空转 | ⚠️ 根因已定位 |

---

## 3. 最终留存的文件清单（路径 + 目的）

> **三端同步状态（2026-12-24）**：
> - 本机 Mac ↔ `haining14:~/xhand-reorient-mjlab/`：所有 `src/`、`assets/robots/`、`scripts/`、`AGENTS.md`、`HANDOFF.md` 已全量同步一致；
> - 本机 Mac ↔ `xhand-robot:~/xhand_deploy/`：精简部署包（`xhand_right_constants.py` + `deploy/blind_spin_policy.py` + `scripts/deploy_blind_spin_real.py` + `data/eval/exp001/blind_spin_v3.*`）已同步并跑通 6 轮实测；
> - 本机独有归档：`assets/objects/cube/{xhand_cube_58mm_r3.stl, tags/*}`、`data/eval/exp001/real_runs/*`（含 1+5 轮真机遥测、`real_vs_sim_analysis.png`、`thumb_snag_hardware.jpg`）。

### 3.1 仓库核心配置与资产
| 路径 | 用途 |
| :--- | :--- |
| `pyproject.toml` / `README.md` / `CHANGELOG.md` / `docs/DEVLOG.md` | 包定义（`mjlab.tasks` 入口）、项目主页、版本变更记录与完整实验/踩坑日志 |
| `AGENTS.md` / `HANDOFF.md` | 长期开发规则 / 本动态交接文档 |
| `assets/robots/xhand_right/model.xml` | 最终生效的 XHand 右手 RL MJCF（M1 胶囊 + M2 动力学 + M3 `solref="0.02 1.5", priority="1"`） |
| `assets/robots/xhand_right/{meshes/*,verify_renders/*}` | 24 视觉 STL + 掌心凸包 STL + M1/M2 验证渲染图 |
| `assets/objects/cube/cube.xml` | 参数化 58 mm / 60 g 方块 MJCF（`solref="0.02 1.5"`） |
| `assets/objects/cube/xhand_cube_58mm_r3.stl` | 可直接切片 3D 打印的 58.0 mm / R3.0 mm 圆角封闭流形 STL（`Euler=2`，PLA 3 墙 + 13–15% Gyroid ≈ 60 g） |
| `assets/objects/cube/tags/{xhand_reorient_tags_A4_1to1.pdf,xhand_reorient_tags_A4_600dpi.png,xhand_reorient_tags_preview.png,cube_tags.json}` | 1:1 精确毫米 A4 贴纸（6×51mm `DICT_4X4_50` 0–23 + `tag36h11` 50/40mm 支架码，OpenCV 验证 `0.001 mm` 误差）与 M6 3D 角点表 |

### 3.2 Python 库（`src/xhand_reorient/`）
| 路径 | 用途 |
| :--- | :--- |
| `src/xhand_reorient/assets/xhand_right_constants.py` | **唯一真理源**：SDK 0..11 顺序、限位、M2 `SYSID_ACTUATOR_PARAMS`/`SYSID_HARDWARE_PROFILE`、`cup_2` 初态、方块生成坐标、`J03 <= 0.20` 硬钳、体/碰撞/Site 匹配模式 |
| `src/xhand_reorient/assets/xhand_right_cfg.py` | `load_xhand_right_spec`、`load_cube_spec`、`get_xhand_right_cfg`、`get_cube_cfg` |
| `src/xhand_reorient/deploy/blind_spin_policy.py` | 零 PyTorch/mjlab 依赖的 50 Hz 部署策略与状态机（自动支持 `onnxruntime` 与 `<1e-6` 等价纯 NumPy 伴生权重） |
| `src/xhand_reorient/sysid/excitation.py` | M2 五阶段正交无碰撞 50 Hz 激励轨迹生成器 |
| `src/xhand_reorient/rl/runner.py` | `XHandOnPolicyRunner`（`MjlabOnPolicyRunner` 子类） |
| `src/xhand_reorient/tasks/__init__.py` | `mjlab.tasks` 入口 |
| `src/xhand_reorient/tasks/common/{actions,cage,curriculums,events,math_utils,metrics,observations,rewards}.py` | M3/M4 共享 MDP 积木（EMA+延迟动作、动态包络、自适应课程、DR 事件、掌心系观测与奖励） |
| `src/xhand_reorient/tasks/blind_spin/{env_cfg,rl_cfg,__init__}.py` | 注册 `XHandRight-BlindSpinZ-50Hz` + 4 组消融（`NoQposErr`、`NoJerk`、`NoDelayFricDR`、`NoPalmDetach`） |

### 3.3 脚本与归档数据
| 路径 | 用途 |
| :--- | :--- |
| `scripts/build_xhand_right_rl_mjcf.py` / `scripts/verify_xhand_right_asset.py` / `scripts/view_xhand_right_interactive.py` | M1/M2/M3 资产构建、全套体检（已对齐 `cup_2` + 200Hz `implicitfast` 并全 PASS）与交互查看 |
| `scripts/sysid_collect_xhand_right.py` / `scripts/sysid_fit_xhand_right.py` | M2 真机 50 Hz 安全采数与五指耦合链 SciPy TRF 离线拟合 |
| `scripts/generate_cube_stl.py` / `scripts/generate_tag_stickers.py` | 58 mm R3.0 圆角方块 STL 与 1:1 A4 ArUco/AprilTag 贴纸 + `cube_tags.json` 生成及 OpenCV 自检 |
| `scripts/train_xhand.py` / `scripts/eval_blind_spin.py` | `mjlab` 训练包装与 GPU 名义/全 DR + CPU 500 Hz Sim2Sim + EGL 渲染评测器 |
| `scripts/export_onnx_blind_spin.py` / `scripts/deploy_blind_spin_real.py` / `scripts/analyze_real_runs.py` | ONNX+NumPy 导出与 500 步 Parity 验收、50 Hz 真机安全部署脚本、真机 vs Sim2Sim 遥测诊断与 4 联图生成 |
| `scripts/mini_ppo_practice.py` | **用户本人手写 PPO 练习骨架**（4 个 TODO；**严禁 Agent 代填**） |
| `data/sysid/{kp80_kd0_ma400,kp150_kd20_ma500,kp130_kd120_ma500}/` | M2 三档真机原始遥测与拟合归档（锁定 `kp130_kd120_ma500`） |
| `data/eval/exp001/` | `EXP-001 v3` 验收数据、Sim2Sim MP4/网格、已导出 `blind_spin_v3.{onnx,npz,json}` 及 `real_runs/`（1+5 轮真机遥测、`real_vs_sim_analysis.png`、`thumb_snag_hardware.jpg`） |
| `docs/XHAND_RIGHT_REORIENT_RL_MASTER.md` | **完整总控技术路线与实验档案**（**V2.3**，脱敏迁入本仓库，含全路线 M0–M9、完整参数表、`ADR-001..012`、`PIT-001..014`） |

---

## 4. 已经踩过的坑与绝对不要再走的死胡同

### A. 资产、硬件与环境坑（`PIT-001..009`）
1. **绝不要用 `xhand_description/.../xhand_right.urdf` 或原生 `xnero_dual.xml`**：前者无几何体且写死 `damping=1, friction=1` 锁死关节；后者含 600 个 0.5 mm 触觉微球碰撞体会拖垮 GPU 并行。
2. **绝不要删掉手掌↔近端指根的 7 组 `<exclude>`**：固定基座手掌 `weldid=0` 为静态体，MuJoCo 不会自动屏蔽静态父体与子连杆碰撞；同时保留远端指尖↔手掌碰撞。
3. **50 Hz RS485 循环内绝不要调用 `read_state(id, True)`**：`send_command()` 已带回最新全手状态（`10.20 ms`），追加 `read_state(True)` 会拉到 `20.36 ms` 导致 `78.7%` 超时；只能用 `send_command() + read_state(id, False)`。
4. **MORLA ROS 2 驱动绝不要用默认 `update_rate`**：源码默认 `10.0 Hz`，必须显式传 `update_rate:=50.0`（或 `80.0`）。
5. **绝不要用 MORLA 默认伺服增益 `kp=80, kd=0, 400 mA`**：实测 `J03 index_bend_joint` 会被静摩擦堵死；且 `J03` 在 `> +0.15 rad` 阻力陡增，动作上限必须保持 `<= +0.20 rad`。
6. **`haining14` 运维红线**：`mujoco_warp 3.11` 中 `nconmax` 是**单环境**上限（勿传 `nworld*24`）；`uv pip install -e .` 必须加 `--no-build-isolation --no-deps`；严禁触碰 GPU `0/1/3`；离屏渲染用 `MUJOCO_GL=egl`。

### B. 物理求解与初态几何坑（`PIT-010`, `PIT-011`）
7. **绝不要退回 `100 Hz Euler (dt=0.01)` 或 `solref=(0.01, 1.0)`**：XHand M2 高刚度（`kp≈9.5, kv≈0.356`）在 `dt=0.01` Euler + `solref=0.01` 下会触发静止弹跳（`off_sq=2.05`）和握拳弹飞；必须维持 **`200 Hz implicitfast (dt=0.005, decimation=4)` + `solref=(0.02, 1.5), priority=1`**。
8. **绝不要把方块放回掌根或用 `action_scale=0.5` + `torque=-4.0`**：XHand 每指仅 2 节屈伸，掌根初态会让策略坍缩为“静止托碗”（`0.03 rev`）；必须维持 `cup_2` 指尖杯初态（`t0Pen=0.00 mm`）、`action_scale=0.75` 与 `torque=-0.3`。

### C. RL 训练与代码/运行坑（`PIT-012` + 工程坑）
9. **无视觉盲转绝不要放开 `std` 上限、设高 `entropy_coef >= 0.002` 或开随机速度踢击**：会诱发训练期噪声抖动作弊、确定性 Sim2Sim 5 秒冻结（`0.17 rev`）；必须保持 `std_range=(0.10, 0.80)`、`entropy_coef=0.0005`、`angvel_z=+25 / cage=-50`，速度踢击留待 M4 视觉任务。
10. **已修复的工程坑（勿回退）**：
    - `cage.py` 必须先判 `isinstance(body_ids, slice)`；
    - `rsl-rl-lib 5.4.2` 评测：`TensorDict` 键为 `"policy"`、`runner.load(path, map_location=device)` 不含 `load_optimizer`、切换 batch 大小前必须清零 `policy.rnn.hidden_state = None`；
    - `deploy_blind_spin_real.py` 必须在 `import numpy` 前锁定 `OMP_NUM_THREADS=1 / OPENBLAS_NUM_THREADS=1`（否则 BLAS 线程争抢引发 `14 ms` 尖峰），且 `finger_state[].temperature` 为原始 16 位 ADC 值（真实指尖摄氏度读 `sensor_data[].calc_temperature`）。

### D. 首次真机实测刚定位的物理坑（`PIT-013`, `PIT-014`）
11. **真机大拇指硅胶触觉垫下沿凸台 + `J02` 金属铰链凹槽卡角弹飞（`PIT-013`）**：实拍见 `data/eval/exp001/real_runs/thumb_snag_hardware.jpg`。M1 光滑胶囊未建模拇指触觉垫下沿外凸 2–3 mm 唇边与下方深 4–5 mm 的裸露铰链凹槽；用尖棱/带块缝的三阶魔方测试时极易钩挂，叠加固件 `tor_max=500` 并非 500 mA 电流硬上限，导致 `J01` 蓄力至 `1741–2000 mA` 后脱扣把魔方猛推至手腕侧。
12. **盲转弹出至手腕不可达区后继续原地空转（`PIT-014`）**：魔方退到手腕侧后超出 XHand 2 节指尖包络，盲转 GRU 无位置观测会维持 `~1.3 Hz` 空转极限环；除防卡防弹射外，治本需按路线推进 M4 + M6 Gemini 335 视觉闭环引入 `cube_pos_palm` 位置反馈。

---

## 5. 尚未完成的待办清单 & 紧接着的第一步操作

### 5.1 待办总清单（严格按 Phase 1 → Phase 2 推进）
- **M3 收尾（当前阶段）**：
  - [x] **M3-A1（ONNX 导出 + 安全上机 + 首次真机 1+5 轮闭环 `DEPLOY-001`）**：已完成 ONNX/NumPy 导出（`1.19e-6` Parity）、CPU 500Hz Sim2Sim（`6.26–6.30 圈`）、58 mm R3.0 方块 STL + A4 贴纸生成，并在真机完成 1+5 轮 50 Hz 零超时闭环，定位 `PIT-013/014`。
  - [ ] **M3-A2（解决 `PIT-013` 真机复测 `DEPLOY-002`）**：换用 P1S 打印好的 `58 mm R3.0` 光滑一体 PLA 方块 + 拇指铰链凹槽贴极薄柔性顺滑过渡贴片 + 支架微前倾 `5°–8°` 复测；如仍偶发 `J01` 蓄力弹射，实测标定 `tor_max ∈ {200, 300, 400}` 堵转电流并在 `deploy_blind_spin_real.py` 增加 `J01` 堵转软泄力护栏与空转自停检测。
  - [ ] **M3-B（4 组科学消融 `EXP-002..005a`）**：在 `haining14` GPU 2 串行跑完已注册的 4 个消融任务（`NoQposErr`、`NoJerk`、`NoDelayFricDR`、`NoPalmDetach`），均跑 `eval_blind_spin.py --sim2sim` 并入档 §7.2。
  - [ ] **M3-C（用户本人手写学习项）**：用户本人补全 `scripts/mini_ppo_practice.py` 的 4 个 TODO 并通过 `--check` 与 `--train`（Agent 仅答疑/Review）。
- **M4（纯 RL 任务 v1：全 $SO(3)$ Cube Reorient）**：
  - [ ] 新建 `src/xhand_reorient/tasks/reorient/`，升级为 45D GRU Actor（36D + `cube_quat_in_palm(4) + goal_quat_diff(4) + visual_stale_flag(1)`）+ 动态目标采样 + `object_disturbance_force` 课程 + 视觉噪声/丢帧/延迟 DR + 拇指高电流/卡滞抑制，训练 `EXP-006`（目标单回合 50 s ≥ 15 次连续达标）。
- **M5（Sim2Sim & Deploy Parity 审计）**：
  - [ ] 独立 CPU 500 Hz `implicitfast` 复验 + `policy.onnx` 导出 + 独立 NumPy 500 帧端到端观测/动作/EMA/延迟 Parity（`< 1e-4`）。
- **M6（Gemini 335 视觉闭环 & 纯 RL 实机验收）**：
  - [ ] 粘贴已生成的 A4 贴纸（`assets/objects/cube/tags/xhand_reorient_tags_A4_1to1.pdf`）+ 标定支架 `tag36h11` 更新 `WRIST_TAG_SITE_*`；接入 Gemini 335（对比 RGB 60fps vs 关散斑全局快门 IR 60fps）与 `cube_tags.json` + MORLA `xhand_adapter`/`PolicyLease` 安全护栏，验收实机连续 ≥ 5 次任意随机目标翻面。
- **Phase 2（M7 → M8 → M9，待 Phase 1 全链路通关后启动）**：
  - [ ] M7：Quest 3 + MORLA + M6 视觉一步到位采 `clip.npz` → MuJoCo 清洗 → AMP + Demo-RSI（与 M3–M6 纯 RL 严格 A/B）
  - [ ] M8：手物配对 Residual Tracking RL（复刻 `wuji-mjlab/pen_spin` 范式，拓展花式翻块/转笔/拧螺丝）
  - [ ] M9：5×3 指尖触觉（`calc_force`, 15D）+ 1s 视觉黑屏抗遮挡三方定量对比

### 5.2 紧接着的第一步操作（接手即执行）

根据现场进度从以下 **两条 M3 收尾路径** 任选其一（或并行）：

1. **选项 A（推荐：按 `PIT-013` 修法复测真机 `DEPLOY-002`，验证彻底消除拇指卡角弹腕）**：
   - 将三阶魔方换为 P1S 打好的 `58 mm R3.0` 光滑一体 PLA 方块（`assets/objects/cube/xhand_cube_58mm_r3.stl`），用窄柔性特氟龙/硅胶贴片顺滑过渡拇指下红框铰链凹槽与触觉垫下沿（不遮挡指腹主工作面），支架向指尖微前倾 `5°–8°`；
   - 在真机控制机 `xhand-robot` 上复测：
     ```bash
     cd ~/xhand_deploy && python3 scripts/deploy_blind_spin_real.py --execute --duration 20
     ```
   - 拉回新遥测后在本机跑 `/opt/anaconda3/bin/python3 scripts/analyze_real_runs.py`，核对 `J01` 峰值电流是否从 `1741–2000 mA` 压降至 `< 1200 mA` 且全程连续旋转不弹腕；如仍偶发卡死蓄力，为 `deploy_blind_spin_real.py` 增加 `J01` 堵转软泄力保护并标定 `tor_max ∈ {200, 300, 400}` 堵转映射。
2. **选项 B（在 `haining14` GPU 2 串行跑完 4 组已注册 M3 消融 `EXP-002..005a`，每组 ~45 min）**：
   ```bash
   cd ~/xhand-reorient-mjlab && \
   for TASK in \
     XHandRight-BlindSpinZ-NoQposErr \
     XHandRight-BlindSpinZ-NoJerk \
     XHandRight-BlindSpinZ-NoDelayFricDR \
     XHandRight-BlindSpinZ-NoPalmDetach; do
     CUDA_VISIBLE_DEVICES=2 /home/loopkok/xhand-reorient-mjlab/.venv/bin/python \
       scripts/train_xhand.py "$TASK" --env.scene.num-envs 4096 --agent.max-iterations 1000
   done
   ```
   每组训完后执行：
   ```bash
   CUDA_VISIBLE_DEVICES=2 MUJOCO_GL=egl /home/loopkok/xhand-reorient-mjlab/.venv/bin/python \
     scripts/eval_blind_spin.py --task <TASK> --checkpoint <CKPT> \
     --num-envs 64 --steps 1000 --sim2sim \
     --render-mp4 data/eval/<NAME>.mp4 --render-grid data/eval/<NAME>_grid.png \
     --out-json data/eval/<NAME>.json
   ```
   并将量化结论回填至总控文档 §7.2。
