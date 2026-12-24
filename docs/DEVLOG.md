# 研发与实验日志（DEVLOG）

> 本文档为 `xhand-reorient-mjlab` 仓库内置的完整工程决策、实验台账与排错知识库（已脱敏，不含任何明文密码或公网主机地址），按时间顺序持续记录 M0 → M9 全流程实测数据与物理归因。

---

## 1. 架构决策日志（ADR-001 ~ ADR-012）

| ID | 日期 | 决策 | 核心依据 |
| :-: | :--- | :--- | :--- |
| **ADR-001** | 2026-12-22 | 以同源 `xhand_nero_description.urdf` 右手子树 + 本地 STL 为唯一真理源，由脚本重构单右手 RL `model.xml` | 既有 `xhand_right.urdf` 无几何且动力学锁死；`xnero_dual.xml` 含 600 微球不适合 GPU 并行；外部 URDF 存在零位与外壳误差风险 |
| **ADR-002** | 2026-12-22 | 主框架锁定 `mjlab`（MuJoCo Warp）+ `rsl-rl`，部署层独立零 PyTorch ONNX/NumPy 状态机 | 轻量透明、易做真机 System ID 与 CPU 500 Hz Sim2Sim 复验，与 ROS 2 系统 Python 完全解耦 |
| **ADR-003** | 2026-12-22 | 全 $SO(3)$ Reorient（M4）前先攻克无视觉单轴盲转（M3） | 隔离视觉与贴码误差，优先跑通 12-DOF 资产 + System ID + 首次真机闭环 |
| **ADR-004** | 2026-12-22 | 锁定 **50 Hz** 控制频率；RS485 严守 `send_command() + read_state(id, False)` 单事务 | M0 实测单事务 `10.20 ms`（`0/150` 超时）；追加 `read_state(True)` 翻倍至 `20.36 ms`（`78.7%` 超时） |
| **ADR-005** | 2026-12-22 | 视觉采用双标签体系（支架 `tag36h11 ID=0` + 方块 6 面 × 4 枚 `DICT_4X4_50 IDs 0–23`）+ Orbbec Gemini 335 | 多码联合 `solvePnP` 抗手指遮挡且消除单面翻转歧义；Gemini 335 兼顾 RGB 60fps 与关散斑全局快门 IR 60fps |
| **ADR-006** | 2026-12-22 | 四指近节掌背双胶囊 + 远节触觉/背壳双胶囊 + 拇指 3 胶囊平顶枕垫 + 掌心合并凸包 + 7 组固定基座近端 `<exclude>` | 保持 ≥4 mm 指缝同时指尖中位拟合误差压至 `0.71 mm`，食指 `-5°` 触碰中指误差与真实 CAD 仅差 `0.28 mm` |
| **ADR-007** | 2026-12-22 | 实体方块锁定 **`58 mm`** 边长、**`60 g`** 质量、**`R 3.0 mm`** 圆角（六面平面 `52×52 mm`）；每面 4 枚 `13.5 mm` ArUco 十字偏心 `16.5 mm` | 50–64 mm 双求解器扫描验证 56–58 mm 包络与翻转余量最优；`16.5 mm` 偏心为 `51×51 mm` 整面贴纸留足整 1-bit（`2.25 mm`）白静区 |
| **ADR-008** | 2026-12-22 | GPU 机使用隔离 `uv` 虚拟环境，固定绑定空闲 RTX 3090（`CUDA_VISIBLE_DEVICES=2`），4096/8192 并行 | 隔离依赖且避开共享卡服务；8192 并行实测 `103.9k` 50 Hz steps/s、显存仅 `569 MiB` |
| **ADR-009** | 2026-12-22 | 锁定真机部署伺服档位 **`mode=3, kp=130, ki=0, kd=120, tor_max=500`** 与 **`delay=20 ms`**（1 拍，DR `1–2` 拍） | 彻底解除 `80/0/400` 档位下 `J03` 静摩擦堵死；留出 RMSE 降至 `10.56 mrad`（500 Hz） |
| **ADR-010** | 2026-12-23 | 严格两阶段串行：Phase 1 纯 RL（M0–M6）跑通全链路后，再启动 Phase 2 人类遥操轨迹 RL（M7 AMP → M8 Residual → M9 触觉） | 建立无污染纯 RL 基线，且 M7 可直接复用 M6 视觉一步采集完整手物配对 `clip.npz` |
| **ADR-011** | 2026-12-23 | M7/M8 统一 50 Hz `clip.npz` 手物配对契约，强制真机抓实物采集 + MuJoCo 自碰撞（`<2.0 mm`）清洗 | 物理接触天然过滤空手重定向自穿模，同一份数据同时服务 AMP 与 Residual Tracking |
| **ADR-012** | 2026-12-23 | GPU 训练步长升级为 **`200 Hz implicitfast (dt=0.005 s, decimation=4)`** + 统一 `solref=(0.02, 1.5), priority=1` + `cup_2` 初态 + `action_scale=0.75` + `GRU(256)+MLP(512,256,128)`、`gamma=0.995`、`T=48`、`std_range=(0.10, 0.80)` | 解决 XHand 高刚度（`kp≈9.5, kv≈0.356`）在 100 Hz Euler 下的接触失稳与盲转噪声作弊；CPU 500 Hz Sim2Sim 达 `6.25 rev/20 s` |

---

## 2. 里程碑实验与实测日志

### 2026-12-22 · M0 & M1：双端压测与独立 RL 资产重构（✅ PASS）
- **RS485 通信实测（`SN 012R320220260204030`, `3 Mbps`, `latency_timer=1 ms`）**：
  - `send_command(mode=0) + read_state(0, False)`：`mean=10.20 ms, p95=10.79 ms, max=10.86 ms`，50 Hz 节拍 **`0/150` 超时**，15/15 帧 `raw_position` 实时刷新；
  - `send_command(mode=0) + read_state(0, True)`：`mean=20.36 ms`，`118/150`（78.7%）超时，禁止在 50 Hz 环使用。
- **GPU 并行吞吐（RTX 3090 24 GB）**：真实 M1 XHand + 58 mm 方块在 `4096` / `8192` 并行下达 `86.6k` / **`103.9k` 50 Hz RL steps/s**（显存 `441 / 569 MiB`）。
- **M1 资产体检（`verify_xhand_right_asset.py`）**：
  - `nbody=14, njnt=12, nu=12, ngeom=50 (24 visual + 19 hard + 7 tactile pad), nsite=12`，总质量 `1.1014 kg`，最小主惯量 `6.139e-7 kg·m²`；
  - 5 组有效姿态 0 穿透；食指 `-5°` 触碰中指穿透 `-3.30 mm` vs 真实 CAD `-3.02 mm`（误差 `0.28 mm`）；四指指尖中位贴合误差 **`0.71 mm`**。

### 2026-12-22 · M2：三档真机 50 Hz System ID（✅ PASS）
| 实验 ID | 固件档位 (`mode/kp/ki/kd/tor_max`) | 最优延迟 | 硬件重复性底噪 | 留出 RMSE (500Hz / 100Hz Euler) | 选型结论 |
| :--- | :--- | :-: | :-: | :-: | :--- |
| `SYSID-001` | `3 / 80 / 0 / 0 / 400`（原默认） | 20 ms | 4.11 mrad | `13.66 / 14.43 mrad` | ❌ `J03` 静摩擦堵死（误差 `42.1 mrad`），远端超调 `16–19%` |
| `SYSID-002` | `3 / 150 / 0 / 20 / 500` | — | 2.49 mrad | *(阶跃对照)* | ⚠️ `J03` 激活但 `kd=20` 阻尼偏小，阶跃超调 `33–39%` |
| **`SYSID-003`** | **`3 / 130 / 0 / 120 / 500`** | **20 ms** | **3.23 mrad** | **`10.56 / 11.32 mrad`** | **✅ 锁定**：全 12 自由度灵敏无振铃，双求解器差距仅 `0.76 mrad` |

### 2026-12-23 · M3 `EXP-001` 迭代演进与 Sim2Sim 验收（✅ PASS）
- **`EXP-001 v1`（废弃 → 定位 `PIT-010/011`）**：`100 Hz Euler` + `solref=0.01` + 掌根初态 + `action_scale=0.5` + `torque=-4.0` → 静止弹跳 `off_sq=2.05` 且策略陷入静止托碗（`0.03 rev`）。
- **`EXP-001 v2`（废弃 → 定位 `PIT-012`）**：切 `200 Hz implicitfast` + `cup_2` 后静止稳定，但 `angvel_z=+10 / cage=-100` + `entropy=0.002` + 无上限 `std`（膨胀至 `0.86`）+ 盲转随机踢击导致训练期噪声抖动作弊，CPU 500 Hz 确定性部署在 `t=5.7 s` 后锁死（`0.17 rev`）。
- **`EXP-001 v3`（锁定基线 ✅）**：`angvel_z=+25 / cage=-50`、移除盲转踢击、`GRU(256)+MLP(512,256,128)`、`gamma=0.995`、`T=48`、`entropy=0.0005`、`std_range=(0.10, 0.80)`，4096 envs × 1000 iter（196.6M 步 / 45 min，0 NaN）：
  - **训练末期**：`MeanRew = +621.17`，`std = 0.14`，`torque_sat = 1.76%`；
  - **GPU 名义评测（64 env）**：存活 **`90.6%`**（915 步），`+1.875 rad/s`，**`5.44 rev / 20 s`**（max `6.26`），`sat = 0.79%`，`jerk = 0.0171 rad`；
  - **GPU 全 14 项 DR + 20/40 ms 延迟（64 env）**：存活 **`78.1%`**（802.5 步），`+1.680 rad/s`，**`4.25 rev / 20 s`**（max `6.35`），`sat = 1.34%`；
  - **独立 CPU 500 Hz `implicitfast` Sim2Sim（`SIM2SIM-001`）**：**`1000/1000` 步（0 掉落）**，`+1.964 rad/s`，**`6.251 rev / 20 s`（2250°）**，8 帧网格核查每 `2.85 s` 匀速转 `+0.92 ± 0.02` 圈，全程平转零穿模。

### 2026-12-23 / 24 · ONNX 导出、实体制作与首次真机闭环（`DEPLOY-001a/b`）
- **ONNX & 纯 NumPy Parity**：`blind_spin_v3.onnx` 与 `blind_spin_v3_weights.npz` 经过 500 步连续 GRU 状态校验，`max|PyTorch-ONNX| = 1.192e-6`、`max|PyTorch-NumPy| = 4.917e-7`；零 PyTorch 部署控制器复跑 CPU 500 Hz Sim2Sim 达 **`6.256 rev`（ONNX）/ `6.267–6.301 rev`（NumPy）**。
- **`DEPLOY-001a`（空手安全演练 10 s，500 拍）**：`0` 报错、`0` 限幅、`cur_sat=0.38%`、`tipMaxT=27°C`，空手 2 s 后因无接触残差（`mean|q-q_cmd|≈15 mrad`）自发停摆；顺手发现并修掉 Linux 多线程 OpenBLAS 导致的 `14 ms` 尖峰，推理延迟压至 `p50=0.109 ms / p95=0.139 ms / max=0.315 ms`。
- **`DEPLOY-001b`（标准三阶魔方 5 轮 × 20 s = 5000 拍）**：
  - **硬实时**：5 轮 **`5000/5000` 拍 `0` 超时**（`dt_max = 20.62–20.78 ms`、`inf_p95 = 0.34–0.37 ms`、`0` 限幅）；
  - **步态验证**：全手 10 主动关节稳定锁频 **`0.92–0.97 Hz`**（波形与相位顺序与 Sim2Sim 高度吻合，`qpos_error ≈ 80 mrad` 真实驱动闭环；Run 1 甚至在 `10–13.8 s` 卡角后无人工干预自恢复）；
  - **关键失败模式暴露（`PIT-013 / PIT-014`）**：5 轮均出现魔方棱角/块缝钩挂在**大拇指硅胶触觉垫下沿外凸台阶（2–3 mm）+ 下方 `J02` 金属铰链凹槽（4–5 mm）**（见实拍 [thumb_snag_hardware.jpg](../data/eval/exp001/real_runs/thumb_snag_hardware.jpg)），导致 `J01` 滞后 `-131~-210 mrad` 且电流冲顶 **`1741–2000 mA`**；脱扣瞬间的弹弓效应将魔方推向手腕不可达区，随后盲转策略维持 `1.3 Hz` 空转极限环。
- **3D 打印方块与贴纸落地**：生成 `xhand_cube_58mm_r3.stl`（实机 P1S 哑光白 PLA 3 墙 + 13–15% Gyroid 打印成品已出炉）及 1:1 A4 矢量贴纸 `xhand_reorient_tags_A4_1to1.pdf` + `cube_tags.json`（OpenCV 24/24 全检出，边长误差 `0.001 mm`）。
- **Orbbec Gemini 335 支架与腕部基准 Tag 光学几何设计**：
  - 装在白色 L 型桌面支架顶面 4 孔上向上加高 `260–270 mm`、向后微偏 `30–35 mm`、俯角 `46°–48°` 横装（距方块中心 `~37.5 cm`，`13.5 mm` 小码约 `25 px`，同时清晰覆盖 2–3 个方块面与腕后基准 Tag）；
  - `tag36h11 ID=0`（`40 mm` 紧凑版或 `50 mm` 主版）刚性固定在黑色腕环正后方 `25–55 mm` 处的白色支架平托板上（严禁贴桌垫），从 CAD 直接读取至 `WRIST_TAG_SITE_*`。

---

## 3. 踩坑与排错知识库（PIT-001 ~ PIT-014）

| ID | 阶段 | 症状 | 根因 | 已验证修法 / 防线 |
| :-: | :-: | :--- | :--- | :--- |
| **PIT-001** | M1 | `xhand_right.urdf` 无法物理仿真 | 无 visual/collision 且关节写死 `damping=1, friction=1` | 切用同源 `xhand_nero_description.urdf` 右手子树重构 |
| **PIT-002** | M1 | 原 URDF 含 34 个退化惯量、`xnero_dual.xml` 含 600 微球 | 厂商虚连杆秩 1 惯量 + 密集微球碰撞对爆炸 | 剥离微球，对 13 实体连杆 3×3 惯量特征分解正定化 |
| **PIT-003** | M1 | 固定基座手掌与 5 指根发生 8 处 `-21.8 mm` 穿透 | MuJoCo 不自动过滤静态体（`weldid=0`）父子碰撞 | 显式添加 7 组手掌↔近端指根 `<exclude>`，保留远端指尖↔手掌碰撞 |
| **PIT-004** | M1 | 方块 `t=0` 生成穿透 `3.7–6.9 mm`、初始力矩飙升 | 初态姿态与生成坐标未校清初始余量 | 调优初态与生成高度，在 `verify_xhand_right_asset.py` 强制门禁 `t0Pen < 0.2 mm` |
| **PIT-005** | M0 | 50 Hz RS485 超时率 `78.7%` + 首帧 CRC 错误 | `send_command()` 后追加 `read_state(True)` 引发双串口事务（`20.36 ms`） | 开串口先丢弃 6 帧被动预热；环内**只用 `send_command + read_state(False)`**（`10.2 ms`） |
| **PIT-006** | M0 | ROS 2 驱动状态每 5 步才刷新一次 | `xhand_control_ros2.cpp` 默认 `update_rate=10.0 Hz` | 启动驱动必须传 `update_rate:=50.0`（或 `80.0`） |
| **PIT-007** | M0 | GPU 机装包超时 & `mujoco_warp 3.11` 50 GB OOM | `pypi.org` 超时；`nconmax` 是单环境上限（非 `naconmax`） | 清华/NJU 镜像 + `--no-build-isolation --no-deps`；`nconmax=24..64` |
| **PIT-008** | M2 | `kp=80, kd=0, 400 mA` 下 `J03` 静摩擦堵死 | 侧摆行程窄且静摩擦大，`kp=80` 破不开静摩擦 | 三档对照锁定 `kp=130, kd=120, 500 mA`（`SYSID-003`） |
| **PIT-009** | M2 | `J00` 常值下垂 `-18 mrad`、`J03 > +0.15 rad` 阻力陡增 | 线束重力偏置 + 侧摆末端机械阻尼 | DR 加入 `encoder_bias ±0.02` + `frictionloss 0.5–1.8×`，动作层硬钳 `J03 <= +0.20 rad` |
| **PIT-010** | M3 | 平掌静止 `off_sq=2.05` 抖动、握拳弹飞方块 3 m | `100 Hz Euler` + `solref=0.01` 在 `kp≈9.5, kv≈0.356` 下违背 Nyquist 与阻尼稳定界 | 升级 **`200 Hz implicitfast (dt=0.005, decimation=4)`** + 统一 `solref=(0.02, 1.5), priority=1`（`off_sq` 降 >3000×） |
| **PIT-011** | M3 | `EXP-001 v1` 坍缩为静止托碗（`0.03 rev`） | 掌根生成距指尖 `10–11 cm` + `action_scale=0.5` + `torque=-4.0` | 切换 `cup_2` 指尖杯初态 + `action_scale=0.75` + `torque=-0.3` |
| **PIT-012** | M3 | `EXP-001 v2` 训练抖动作弊、CPU Sim2Sim `5.7 s` 冻结 | `std` 无上限（飙至 `0.86`）+ `entropy=0.002` + 盲转踢击 + 奖惩比偏弱 | `angvel_z=+25 / cage=-50`、去盲转踢击、`GRU(256)`、`gamma=0.995`、`T=48`、`entropy=0.0005`、`std_range=(0.10, 0.80)` |
| **PIT-013** | M3 实机 | 真机魔方卡在拇指并被突然猛推到手腕侧 | 拇指硅胶触觉垫下沿外凸台阶（2–3 mm）+ 下方 `J02` 金属铰链凹槽（4–5 mm）钩挂魔方锐棱与块缝；固件 `tor_max=500` 非 500 mA 硬钳导致 `J01` 蓄力 `1741–2000 mA` 脱扣弹射 | 换用 `58 mm R3.0` 光滑一体 PLA 方块 + 拇指凹槽柔性顺滑过渡贴片 + 支架前倾 `5°–8°` + 标定 `tor_max` 堵转上限与软泄力保护 |
| **PIT-014** | M3 实机 | 方块弹出至手腕区后四指够不着但持续原地空转 | XHand 2 节指尖物理够不到掌根/手腕区，且盲转 GRU 无位置观测维持 `1.3 Hz` 极限环 | 治标加空载自停检测；治本推进 M4 + M6 Gemini 335 视觉闭环引入 `cube_pos_palm` 位置反馈 |
