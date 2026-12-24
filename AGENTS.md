# AGENTS.md — `xhand-reorient-mjlab` 项目长期开发规则

本仓库用于 RobotEra **XHAND 1 右手（12-DOF）** 在 `mjlab`（MuJoCo Warp）上的掌内转方块（In-Hand Cube Reorientation）RL 训练与 Sim2Real 实机部署。

> **唯一长期总控档案（Living Master Document）**：
> [`docs/XHAND_RIGHT_REORIENT_RL_MASTER.md`](./docs/XHAND_RIGHT_REORIENT_RL_MASTER.md)
> 所有里程碑门禁、ADR 决策、实验数据与踩坑库均以该文档为准；每完成一个已验证里程碑、消融或真机实验后须同步更新。

---

## 1. 三端运行环境与常用命令

### 1.1 本机 macOS（代码编辑 / 资产与贴纸生成 / 离线 Sim2Sim 与真机遥测分析）
- **仓库根目录**：`/Users/a1234/Desktop/xhand-reorient-mjlab`（GitHub 远端：`https://github.com/loopkok/xhand-reorient-mjlab.git`，主分支 `main`）
- **Conda 环境**：`base`
- **Python 绝对路径**：`/opt/anaconda3/bin/python3`（Python 3.13.5，`mujoco 3.12.0`、`cv2 5.0.0`、`numpy`、`scipy`、`PIL`、`matplotlib`）
- **本地 `uv`**：`/Users/a1234/.local/bin/uv`

```bash
# M1/M2/M3 资产全套体检（12 关节契约 / 自碰撞 / 胶囊贴合 / CPU 500Hz & GPU 200Hz 方块沉降）
/opt/anaconda3/bin/python3 scripts/verify_xhand_right_asset.py --no-render

# 从 MORLA URDF/STL 重新生成 model.xml（仅当修改构建逻辑或常量后执行）
/opt/anaconda3/bin/python3 scripts/build_xhand_right_rl_mjcf.py

# 本机 CPU 500Hz 验证部署侧控制器（零 PyTorch/mjlab 依赖）
/opt/anaconda3/bin/python3 scripts/deploy_blind_spin_real.py --sim-verify

# 拉回真机遥测后做 Sim-vs-Real 波形与电流分析
/opt/anaconda3/bin/python3 scripts/analyze_real_runs.py

# 本机交互查看器（按 2/3/4 键切换视觉/碰撞/Site 组）
/opt/anaconda3/bin/python3 scripts/view_xhand_right_interactive.py --cube-mm 58

# 校验用户手写 PPO 练习脚本单元测试（严禁代填 TODO）
/opt/anaconda3/bin/python3 scripts/mini_ppo_practice.py --check
```

### 1.2 GPU 训练机 `haining14`（`mjlab` GPU 并行训练 / 评估 / ONNX 导出 / EGL 渲染）
- **SSH**：`ssh haining14`（主机与端口配置在本地 `~/.ssh/config`，仓库目录 `~/xhand-reorient-mjlab`；严禁将公网 IP 或密码写入公开仓库）
- **隔离 `uv` 虚拟环境 Python 绝对路径**：`/home/loopkok/xhand-reorient-mjlab/.venv/bin/python`
  - 软件栈：`Python 3.11.15`、`torch 2.7.1+cu128`、`mujoco 3.11.0`、`warp 1.20.1`、`mujoco_warp 3.11.0`、`mjlab`、`rsl-rl-lib 5.4.2`、`onnxruntime 1.32.0`
- **强制环境变量**：
  - `CUDA_VISIBLE_DEVICES=2`（空闲 RTX 3090 24 GB；**严禁使用 GPU 0 / 1 / 3**，正在运行 vLLM 服务）
  - `MUJOCO_GL=egl`（离屏渲染用 EGL；未装 `osmesa`）
- **国内镜像与离线安装**：`pypi.org` 直连超时；可编辑安装必须带 `--no-build-isolation --no-deps`，新增依赖使用 `--default-index https://pypi.tuna.tsinghua.edu.cn/simple --extra-index-url https://mirrors.nju.edu.cn/pytorch/whl/cu128`。

```bash
# 训练 M3 盲转任务（4096 并行 × 1000 iter = 196.6M 步，耗时 ~45 min）
cd ~/xhand-reorient-mjlab && \
CUDA_VISIBLE_DEVICES=2 /home/loopkok/xhand-reorient-mjlab/.venv/bin/python \
  scripts/train_xhand.py XHandRight-BlindSpinZ-50Hz \
  --env.scene.num-envs 4096 --agent.max-iterations 1000

# 评测：自动跑 GPU 名义 + GPU 全 DR + 独立 CPU 500Hz Sim2Sim + EGL 录像/8 帧网格
cd ~/xhand-reorient-mjlab && \
CUDA_VISIBLE_DEVICES=2 MUJOCO_GL=egl /home/loopkok/xhand-reorient-mjlab/.venv/bin/python \
  scripts/eval_blind_spin.py \
  --task XHandRight-BlindSpinZ-50Hz \
  --checkpoint logs/rsl_rl/xhand_blind_spin/<RUN_DIR>/model_999.pt \
  --num-envs 64 --steps 1000 --sim2sim \
  --render-mp4 data/eval/<OUT>.mp4 --render-grid data/eval/<OUT>_grid.png \
  --out-json data/eval/<OUT>.json

# 导出 ONNX + 伴生纯 NumPy 权重并跑 500 步 GRU 序列 Parity（门禁 < 1e-5）
cd ~/xhand-reorient-mjlab && \
CUDA_VISIBLE_DEVICES=2 /home/loopkok/xhand-reorient-mjlab/.venv/bin/python \
  scripts/export_onnx_blind_spin.py \
  --task XHandRight-BlindSpinZ-50Hz \
  --checkpoint logs/rsl_rl/xhand_blind_spin/<RUN_DIR>/model_999.pt \
  --out-dir data/eval/exp001 --name blind_spin_v3
```

### 1.3 实体真机控制机（XHand 1 右手 RS485）
- **SSH**：`ssh xhand-robot`（局域网真机控制机，IP/用户名配置在本地 `~/.ssh/config`；独立部署目录 `~/xhand_deploy`，遥测日志目录 `~/xhand_deploy_runs`）
- **Python 绝对路径**：`/usr/bin/python3`（Python 3.10.12，`numpy 1.26.4`、`xhand_controller 1.1.7`；未装 `onnxruntime`，`BlindSpinController` 自动无损切用 `<1e-6` 等价纯 NumPy 权重，单步 `p50=0.11 ms`）
- **硬件信息**：`/dev/ttyUSB0 @ 3,000,000 baud`，`FTDI latency_timer = 1 ms`，`SN 012R320220260204030`，SDK `1.4.2`，掌心固件 `1.4.3`
- **锁定实机伺服档位（M2 标定）**：`mode=3, kp=130, ki=0, kd=120, tor_max=500`
- **真机 50 Hz 铁律**：
  1. 必须在 `import numpy` 前锁定 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`（防止 Linux BLAS 线程争抢引发 `>10 ms` 尖峰与周期超时）；
  2. 打开串口后先发 6 帧被动预热清首帧 CRC；50 Hz 环路内**只能**调用 `send_command() + read_state(id, False)`（`~10.3 ms`，`0` 超时），**严禁**调用 `read_state(id, True)`（会翻倍到 `20.36 ms`）；
  3. 启动 MORLA ROS 2 驱动 `xhand_control_ros2` 时**必须**显式传入 `update_rate:=50.0`（或 `80.0`，源码默认仅 `10.0 Hz`）；
  4. `finger_state[].temperature` 为 16 位原始寄存器（非摄氏度），真实指尖摄氏度读 `sensor_data[].calc_temperature`；固件 `tor_max=500` 并非 `500 mA` 硬上限（近端堵转可冲至 `~2000 mA`），连续跑 2–3 轮重负载后应让拇指休息 30–60 秒散热。

```bash
# 真机控制机 3 步渐进安全执行（均在 ~/xhand_deploy 下运行）
python3 scripts/deploy_blind_spin_real.py --dry-run                 # 1. 离线契约与耗时检查
python3 scripts/deploy_blind_spin_real.py --air-test --duration 10  # 2. 空手 10s 安全演练
python3 scripts/deploy_blind_spin_real.py --execute --duration 20   # 3. 放实体方块 20s 闭环
```

---

## 2. 项目核心目录与架构约定

```text
xhand-reorient-mjlab/
├── AGENTS.md                        # 本文件：长期规则与硬性约束
├── HANDOFF.md                       # 动态交接状态：当前参数、进度、踩坑红线与下一步
├── CHANGELOG.md                     # 语义化版本变更日志
├── docs/
│   ├── XHAND_RIGHT_REORIENT_RL_MASTER.md  # 完整总控技术路线、实验台账与踩坑库（V2.3，唯一真理源）
│   └── DEVLOG.md                          # 精简速览版决策/实验/排错日志
├── pyproject.toml                   # 包配置与 [project.entry-points."mjlab.tasks"] 自动发现
├── assets/
│   ├── robots/xhand_right/
│   │   ├── model.xml                # 自动生成的 XHand 右手 RL MJCF（禁止手改）
│   │   ├── meshes/                  # 24 个视觉 STL + right_palm_hull.stl
│   │   └── verify_renders/          # M1/M2 验证渲染图
│   └── objects/cube/
│       ├── cube.xml                 # 参数化方块 MJCF（默认 58mm / 60g, solref="0.02 1.5"）
│       ├── xhand_cube_58mm_r3.stl   # 可直接切片打印的 58mm R3.0 封闭流形方块 STL
│       └── tags/                    # 1:1 A4 矢量 ArUco+AprilTag PDF/PNG 与 M6 cube_tags.json
├── src/xhand_reorient/
│   ├── assets/
│   │   ├── xhand_right_constants.py # 唯一常量真理源：SDK 0..11 顺序、限位、M2 参数、cup_2 初态
│   │   └── xhand_right_cfg.py       # MjSpec 加载器与 mjlab EntityCfg 封装
│   ├── deploy/blind_spin_policy.py  # 零 PyTorch/mjlab 依赖的 50Hz ONNX/NumPy 部署状态机
│   ├── sysid/excitation.py          # M2 五阶段正交无碰撞 50Hz SysID 激励生成器
│   ├── rl/runner.py                 # XHandOnPolicyRunner（继承 MjlabOnPolicyRunner）
│   └── tasks/
│       ├── __init__.py              # mjlab 任务入口
│       ├── common/                  # 可复用 MDP 积木（actions/cage/curriculums/events/math_utils/metrics/observations/rewards）
│       └── blind_spin/              # M3 任务注册（env_cfg.py, rl_cfg.py, __init__.py）
├── scripts/                         # 资产构建/体检、方块与贴纸生成、SysID、训练/评测、ONNX 导出、真机部署与遥测分析、手写 PPO
└── data/
    ├── sysid/                       # M2 三档真机 50Hz 原始遥测、拟合 JSON 与对比图（锁定 kp130_kd120_ma500）
    └── eval/                        # 评测 JSON、Sim2Sim MP4/网格、导出 ONNX/NumPy 模型包、真机运行遥测与实拍证据
```

### 关键架构约定
1. **12 关节唯一顺序**：训练、ONNX 导出、Sim2Sim 与真机部署必须严格沿用 `HAND_JOINT_NAMES` 的 SDK `0..11` 索引顺序，**禁止**隐式按字母排序。
2. **坐标系约定**：桌面支架掌心朝上配置为 `PALM_UP_ROOT_QUAT = (0, √2/2, 0, √2/2)`，在 `right_hand_link` 局部系下 `+X` = 掌心法向（世界 `+Z`）、`+Z` = 手腕指向指尖（世界 `+X`）、`+Y` = 小指指向拇指（世界 `-Y`）。所有旋转轴、方块生成与相对观测必须在 `right_hand_link` 局部系推导。
3. **仿真与控制时序**：策略控制频率锁定 **50 Hz（`step_dt = 0.02 s`）**；GPU 训练使用 **`200 Hz implicitfast`（`dt = 0.005 s, decimation = 4`）**，Sim2Sim 交叉验证使用独立 **CPU `500 Hz implicitfast`（`dt = 0.002 s`，每拍 10 子步）**。
4. **资产单一来源**：`model.xml` 必须由 `scripts/build_xhand_right_rl_mjcf.py` 读取 `xhand_right_constants.py` 自动生成，禁止直接手工编辑 `model.xml`。

---

## 3. 硬性约束

### 3.1 受保护的核心文件（切勿随意修改）
- `src/xhand_reorient/assets/xhand_right_constants.py`：SDK `0..11` 顺序、手册限位、M2 实测 `SYSID_ACTUATOR_PARAMS` / `SYSID_HARDWARE_PROFILE`、`SYSID_TRANSPORT_DELAY_MS = 20.0` 及 `J03 <= 0.20 rad` 硬钳；未经重新标定禁止篡改。
- `assets/robots/xhand_right/model.xml`：自动生成产物；如需修改，改构建脚本/常量后重新生成并跑全套体检。
- `data/sysid/kp130_kd120_ma500/` 与 `data/eval/exp001/`：已验收的 SysID、Sim2Sim、导出模型与真机首测证据，只读归档（新实验请新建目录或追加新文件）。
- `scripts/mini_ppo_practice.py`：**用户本人手写 RL 练习**，内含 4 个 `TODO` 块——**严禁代填 `TODO`**（仅在用户要求时答疑或 Review）。
- 外部仓库 `/Users/a1234/Desktop/MORLA/`：**严禁修改外部 MORLA 仓库的任何源码、配置或文档**（本项目总控文档已迁入本仓库 `docs/XHAND_RIGHT_REORIENT_RL_MASTER.md`）。

### 3.2 修改、验证与安全纪律
1. **先确认计划再改代码**：涉及 MDP 设计、奖励/DR、资产或真机部署脚本的非平凡修改，先与用户确认改动方案与验证标准再动手。
2. **改完必须跑对应验证**：
   - 改资产/常量 → 本机跑 `verify_xhand_right_asset.py --no-render`（必须 `ALL M1 AUTOMATED CHECKS PASSED!`）；
   - 改 RL 任务 → 同步至 `haining14`，在 `CUDA_VISIBLE_DEVICES=2` 先跑 1–5 iter 冒烟（0 NaN），长训后必须跑 `eval_blind_spin.py --sim2sim` 与录像/网格肉眼检查；
   - 改部署策略/导出 → 必过 500 步 Parity（`<1e-5`）+ `deploy_blind_spin_real.py --sim-verify` + 真机先 `--dry-run` → `--air-test` → 再 `--execute`（且**未经用户现场确认安全，禁止远程让物理真机动起来**）。
3. **真机硬件安全红线（仿真通过 ≠ 实机验收通过）**：实机脚本必须包含串口独占检查（`fuser`）、右手型号校验、平滑 C2 归位/停泊（`<= 0.45 rad/s`）、非阻塞 50 Hz 心跳保活（严禁阻塞 `input()` 断心跳）、异常与 `Ctrl-C` 时的 `finally:` 平滑停泊 + 强切 `PASSIVE_MODE = 0`（停泊断力后再写盘）。
4. **安全与机密**：**严禁**在任何代码、Markdown 文档或日志中写入明文 SSH 密码、Token 或凭证。
5. **留痕更新**：重要实验、消融、Sim2Sim 与真机结果须同步追加至 `docs/XHAND_RIGHT_REORIENT_RL_MASTER.md`、`docs/DEVLOG.md` 与根目录 `HANDOFF.md`。

---

> **接手指引**：接手最新开发进度、当前生效超参、已踩坑红线（含最新真机拇指卡角分析）与紧接着的下一步操作时，**请务必同步阅读根目录的 [`HANDOFF.md`](./HANDOFF.md)**。
