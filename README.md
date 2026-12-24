# xhand-reorient-mjlab

RobotEra **XHAND 1 右手（12-DOF + 5×3 指尖触觉）** 在 [`mjlab`](https://github.com/mujocolab/mjlab)（MuJoCo Warp）上的**掌内转方块（In-Hand Cube Reorientation）** RL 训练与 Sim2Real 实机部署工程仓库。

- **设计参考**：[`wuji-technology/wuji-mjlab`](https://github.com/wuji-technology/wuji-mjlab) + [`ruoyiqiao/mjlab_hand`](https://github.com/ruoyiqiao/mjlab_hand)
- **当前版本**：**`v0.4.0`**（Phase 1 M0–M2 全验收通过；M3 `EXP-001 v3` 盲转基线通过 `1.19e-6` ONNX Parity、独立 CPU 500 Hz Sim2Sim **`6.26–6.30 圈/20 s`**，并完成首次真机 1+5 轮 50 Hz 零超时闭环与实机物理归因）
- **核心文档**：[完整总控技术路线 docs/XHAND_RIGHT_REORIENT_RL_MASTER.md](docs/XHAND_RIGHT_REORIENT_RL_MASTER.md) · [CHANGELOG.md](CHANGELOG.md) · [精简实验日志 docs/DEVLOG.md](docs/DEVLOG.md) · [开发规范 AGENTS.md](AGENTS.md) · [动态交接 HANDOFF.md](HANDOFF.md)

---

## 阶段成果一览

| M1 胶囊碰撞覆盖（中位误差 `0.71 mm`） | M2 真机 50 Hz System ID 留出验证（`10.56 mrad`） |
| :---: | :---: |
| ![M1 Collision Overlay](assets/robots/xhand_right/verify_renders/02_collision_overlay.png) | ![M2 SysID Validation](data/sysid/kp130_kd120_ma500/plots/02_heldout_validation_overlay.png) |

| M3 CPU 500 Hz `implicitfast` Sim2Sim（`6.25 圈/20 s`，0 掉落） | M3 首次真机 50 Hz 闭环 Sim-vs-Real 遥测对比（`0/5000` 超时） |
| :---: | :---: |
| ![M3 Sim2Sim Grid](data/eval/exp001/sim2sim_500hz_grid.png) | ![M3 Real vs Sim](data/eval/exp001/real_runs/real_vs_sim_analysis.png) |

---

## 技术路线与进度看板（Phase 1 纯 RL 全链路 → Phase 2 人类遥操 RL）

| 阶段 | 期别 | 目标 | 关键量化结果 / 验收门禁 | 状态 |
| :-: | :-: | :--- | :--- | :-: |
| **M0** | Phase 1 | 双端环境与硬件实测 | RS485 `send_command + read_state(False)` = `10.20 ms`（50 Hz `0/150` 超时）；RTX 3090 8192 并行 `103.9k` 50 Hz steps/s | ✅ 完成 |
| **M1** | Phase 1 | XHand 右手 RL 资产重构 | 独立 `model.xml`（19 硬胶囊 + 7 触觉垫 + 掌心凸包 + 12 site），指尖贴合 `0.71 mm`，锁定 `58 mm / 60 g` 方块 | ✅ 完成 |
| **M2** | Phase 1 | 真机执行器 System ID | 三档真机 50 Hz 实测锁定 `mode=3, kp=130, ki=0, kd=120, tor_max=500` 与 `delay=20 ms`，留出 RMSE **`10.56 mrad`** | ✅ 完成 |
| **M3** | Phase 1 | 纯 RL v0：单轴 Z 掌内盲转 | `EXP-001 v3` CPU 500 Hz Sim2Sim **`6.25–6.30 圈/20 s`**；ONNX Parity **`1.19e-6`**；真机 1+5 轮 `0` 超时跑出 `0.92–0.97 Hz` 周期步态，定位 `PIT-013/014`；待换 58 mm 圆角块复测与 4 组消融 | 🟡 收尾中 |
| **M4** | Phase 1 | 纯 RL v1：全 $SO(3)$ Reorient | 45D GRU Actor + Privileged Critic + 动态目标 + 外力冲击课程 + 拇指高载抑制 | ⬜ 待启动 |
| **M5** | Phase 1 | Sim2Sim 与 Deploy Parity 审计 | CPU 500 Hz + ONNX + 独立 NumPy 500 帧端到端 `< 1e-4` 校验 | ⬜ 待启动 |
| **M6** | Phase 1 | Gemini 335 视觉闭环 & 真机验收 | 58 mm 方块 STL 与 1:1 A4 贴纸/`cube_tags.json` 已就绪；接入 Gemini 335 验收实机连续 ≥5 次翻面 | ⬜ 待启动 |
| **M7–M9** | Phase 2 | 人类遥操轨迹 RL & 触觉进阶 | M7 Quest 3 配对采数 + AMP/Demo-RSI → M8 Residual Tracking RL → M9 5×3 指尖触觉抗遮挡 | ⬜ 规划中 |

---

## 核心工程规格速查

- **物理与控制**：GPU 训练 `200 Hz implicitfast (dt=0.005 s, decimation=4)` → **严格 `50 Hz` 策略（`step_dt=0.02 s`）**；Sim2Sim 使用独立 CPU `500 Hz implicitfast (dt=0.002 s)`；手/块统一 `solref="0.02 1.5", priority="1"`。
- **锁定真机档位（M2）**：`mode=3, kp=130, ki=0, kd=120, tor_max=500`，实测闭环延迟 `20 ms`（1 拍），`J03 index_bend_joint` 动作上限硬钳 `<= +0.20 rad`。
- **3D 打印方块（可直接切片）**：[assets/objects/cube/xhand_cube_58mm_r3.stl](assets/objects/cube/xhand_cube_58mm_r3.stl)
  - 外尺寸 `58.0 × 58.0 × 58.0 mm`，`R 3.0 mm` 精确圆角，封闭流形 `Euler = 2`，六面纯平区 `52.0 × 52.0 mm`；
  - Bambu P1S + 哑光 PLA 推荐切片：**0.20 mm 层高、3 墙、顶底 5 层、螺旋体（Gyroid）13%–15% 填充 ≈ `60 g`**，免支撑。
- **1:1 视觉标定贴纸（已通过 OpenCV `0.001 mm` 检码自检）**：
  - 矢量 A4 打印 PDF：[assets/objects/cube/tags/xhand_reorient_tags_A4_1to1.pdf](assets/objects/cube/tags/xhand_reorient_tags_A4_1to1.pdf)（6 张 `51×51 mm` 整面贴纸 `DICT_4X4_50 IDs 0–23` + 支架 `tag36h11 ID=0` `50/40 mm` 双尺寸 + 100 mm 标尺 + 六面折叠图）；
  - M6 3D 角点标定表：[assets/objects/cube/tags/cube_tags.json](assets/objects/cube/tags/cube_tags.json)。

---

## 仓库目录结构

```text
xhand-reorient-mjlab/
├── README.md                              # 项目总览与快速开始
├── CHANGELOG.md                           # 版本变更记录（v0.1.0 ~ v0.4.0）
├── AGENTS.md                              # 长期开发规范、三端环境与安全硬约束
├── HANDOFF.md                             # 当前动态交接状态与下一步待办
├── pyproject.toml                         # 包配置与 mjlab.tasks 自动注册入口
├── docs/
│   ├── XHAND_RIGHT_REORIENT_RL_MASTER.md  # 完整总控技术路线、MDP 数学设计、M0-M9 验收门禁与完整实测档案（V2.3）
│   └── DEVLOG.md                          # 精简速览版架构决策（ADR-001..012）与排错库（PIT-001..014）
├── assets/
│   ├── robots/xhand_right/
│   │   ├── model.xml                      # XHand 1 右手 RL MJCF（由脚本生成，含 M2 辨识动力学）
│   │   ├── meshes/                        # 24 视觉 STL + right_palm_hull.stl
│   │   └── verify_renders/                # M1/M2 验证渲染图
│   └── objects/cube/
│       ├── cube.xml                       # 参数化方块 MJCF
│       ├── xhand_cube_58mm_r3.stl         # 58mm R3.0 可直接打印 STL
│       └── tags/                          # 1:1 A4 贴纸 PDF/PNG 与 cube_tags.json
├── src/xhand_reorient/
│   ├── assets/                            # SDK 0..11 唯一常量真理源与 mjlab EntityCfg
│   ├── deploy/                            # 零 PyTorch/mjlab 依赖的 50Hz ONNX/NumPy 部署状态机
│   ├── sysid/                             # M2 五阶段正交无碰撞 50Hz SysID 激励生成器
│   ├── rl/                                # XHandOnPolicyRunner
│   └── tasks/
│       ├── common/                        # 可复用 MDP 积木（EMA+延迟动作/动态 Cage/DR/观测/奖励）
│       └── blind_spin/                    # M3 盲转基线与 4 组消融任务注册
├── scripts/                               # 资产构建/体检、方块与贴纸生成、SysID、训练/评测、ONNX 导出、真机部署与分析、手写 PPO
└── data/
    ├── sysid/                             # M2 三档真机 50Hz 原始遥测、拟合参数与对比图
    └── eval/exp001/                       # EXP-001 v3 验收 JSON、Sim2Sim 视频/网格、ONNX/NumPy 模型包、真机 1+5 轮遥测与分析图
```

---

## 快速开始

### 1. 本机离线体检与 Sim2Sim 验证（CPU MuJoCo）
```bash
# 全套 M1/M2/M3 资产体检（结构 / 自碰撞 / 胶囊误差 / CPU 500Hz & GPU 200Hz 方块沉降）
python3 scripts/verify_xhand_right_asset.py --no-render

# 用部署侧零 PyTorch 控制器复验 EXP-001 v3（CPU 500Hz implicitfast，应复现 ~6.26-6.30 圈/20s）
python3 scripts/deploy_blind_spin_real.py --sim-verify

# 重新生成 58mm 圆角方块 STL 或 1:1 A4 贴纸套件
python3 scripts/generate_cube_stl.py
python3 scripts/generate_tag_stickers.py

# 交互查看器 / 用户手写 PPO 单元测试
python3 scripts/view_xhand_right_interactive.py --cube-mm 58
python3 scripts/mini_ppo_practice.py --check
```

### 2. GPU 并行训练、评测与 ONNX 导出（`mjlab` + MuJoCo Warp）
```bash
# 训练 M3 盲转基线（4096 envs x 1000 iters = 196.6M steps）
CUDA_VISIBLE_DEVICES=2 python scripts/train_xhand.py XHandRight-BlindSpinZ-50Hz \
  --env.scene.num-envs 4096 --agent.max-iterations 1000

# 评测：GPU 名义 + GPU 全 DR + 独立 CPU 500Hz Sim2Sim + EGL 录像与 8 帧网格
CUDA_VISIBLE_DEVICES=2 MUJOCO_GL=egl python scripts/eval_blind_spin.py \
  --task XHandRight-BlindSpinZ-50Hz --checkpoint <MODEL_999.PT> \
  --num-envs 64 --steps 1000 --sim2sim \
  --render-mp4 data/eval/out.mp4 --render-grid data/eval/out_grid.png \
  --out-json data/eval/out.json

# 导出显式 GRU 状态 ONNX + 伴生纯 NumPy 权重并跑 500 步 Parity 验收（< 1e-5）
CUDA_VISIBLE_DEVICES=2 python scripts/export_onnx_blind_spin.py \
  --task XHandRight-BlindSpinZ-50Hz --checkpoint <MODEL_999.PT> \
  --out-dir data/eval/exp001 --name blind_spin_v3
```

### 3. 实体 XHand 右手安全 50 Hz 闭环部署
```bash
# Step 1: 离线契约与推理延迟体检（单线程 BLAS 下 p50 ≈ 0.11 ms）
python3 scripts/deploy_blind_spin_real.py --dry-run

# Step 2: 空手 10 秒安全演练（验证 C2 柔和归位、50 Hz 零超时、平滑开掌与 PASSIVE_MODE=0）
python3 scripts/deploy_blind_spin_real.py --air-test --duration 10

# Step 3: 放 ~58 mm 实体方块 20 秒闭环旋转（随时 Ctrl-C 柔和停泊断力）
python3 scripts/deploy_blind_spin_real.py --execute --duration 20

# 拉回遥测后运行 Sim-vs-Real 波形与电流分析
python3 scripts/analyze_real_runs.py
```

---

## 安全与许可说明

- 任何真机脚本严禁在 50 Hz RS485 环路内调用 `read_state(id, True)`，严禁阻塞主循环心跳，退出与 `Ctrl-C` 必须平滑停泊并切回 `PASSIVE_MODE = 0`。
- 仓库内不包含任何明文密码、私有密钥或公网主机地址。
