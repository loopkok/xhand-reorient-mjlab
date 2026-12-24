# Changelog

本项目遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) 规范，按里程碑与实机验证节点维护版本变更。详细实验数据、架构决策与踩坑归因见 [docs/DEVLOG.md](docs/DEVLOG.md)。

---

## [Unreleased]

### Planned
- **M3 收尾 (`DEPLOY-002` & 消融)**：使用 58 mm R3.0 光滑一体 PLA 方块 + 拇指凹槽顺滑过渡贴片 + 支架微前倾 `5°–8°` 复测 `EXP-001 v3`，验证消除 `PIT-013` 卡角弹腕；补跑 4 组已注册消融（`EXP-002..005a`）并记录量化对照。
- **M4 (`XHandRight-Reorient-50Hz`)**：升级为 45D GRU Actor 全 $SO(3)$ 重定位，引入动态目标、外力冲击课程、视觉丢帧/噪声 DR 与拇指高电流/卡滞抑制。
- **M5 / M6**：端到端 500 帧 Deploy Parity 审计 + Orbbec Gemini 335 + 24-ArUco / `tag36h11` 视觉闭环实机验收。
- **Phase 2 (M7–M9)**：Quest 3 人类遥操配对采数 + AMP / Demo-RSI + Residual Tracking RL + 5×3 指尖触觉抗遮挡融合。

---

## [0.4.0] - 2026-12-24

### Added
- **ONNX + 纯 NumPy 双后端部署导出链路**：
  - 新增 [src/xhand_reorient/deploy/blind_spin_policy.py](src/xhand_reorient/deploy/blind_spin_policy.py)（零 PyTorch / `mjlab` / ROS 2 依赖的 50 Hz `BlindSpinController`，自动支持 `onnxruntime` 与 `<1e-6` 等价纯 NumPy 伴生权重）；
  - 新增 [scripts/export_onnx_blind_spin.py](scripts/export_onnx_blind_spin.py)，导出含 `obs_normalizer` + 显式 `GRU(256)` 隐状态的 `data/eval/exp001/blind_spin_v3.{onnx, _weights.npz, _meta.json}`，通过 500 步连续序列 Parity 验收（`max|PyTorch-ONNX| = 1.19e-6`，`max|PyTorch-NumPy| = 4.92e-7`）。
- **真机 50 Hz 安全部署脚本与遥测分析**：
  - 新增 [scripts/deploy_blind_spin_real.py](scripts/deploy_blind_spin_real.py)，提供 `--dry-run` / `--sim-verify` / `--air-test` / `--execute` 四级渐进安全模式，内置独占串口检查、6 帧预热、`send_command + read_state(False)` 单事务、C2 柔和归位/停泊、非阻塞 50 Hz 心跳保活、异常/Ctrl-C 强切 `PASSIVE_MODE=0`；
  - 完成 **`DEPLOY-001a`（空手 10 s）** 与 **`DEPLOY-001b`（三阶魔方 5 轮 × 20 s = 5000 拍）** 实机闭环测试，归档全量遥测、4 联对比图 `real_vs_sim_analysis.png` 与拇指卡角实拍 `thumb_snag_hardware.jpg`，并新增 [scripts/analyze_real_runs.py](scripts/analyze_real_runs.py)。
- **3D 可打印方块与 1:1 视觉贴纸套件**：
  - 新增 [scripts/generate_cube_stl.py](scripts/generate_cube_stl.py) 生成精确 Minkowski 和封闭流形 STL [assets/objects/cube/xhand_cube_58mm_r3.stl](assets/objects/cube/xhand_cube_58mm_r3.stl)（`58.0 mm`, `R 3.0 mm`, `Euler=2`, 平面区 `52×52 mm`）；
  - 新增 [scripts/generate_tag_stickers.py](scripts/generate_tag_stickers.py) 生成 1:1 矢量 A4 PDF [xhand_reorient_tags_A4_1to1.pdf](assets/objects/cube/tags/xhand_reorient_tags_A4_1to1.pdf)、600 DPI PNG 与 [cube_tags.json](assets/objects/cube/tags/cube_tags.json)，通过 OpenCV 24/24 检码（`0.001 mm` 误差）与虚拟多面 `solvePnP` 零误差自检。
- **工程交接与研发文档**：迁入完整脱敏总控技术路线 [docs/XHAND_RIGHT_REORIENT_RL_MASTER.md](docs/XHAND_RIGHT_REORIENT_RL_MASTER.md)（V2.3），新增 `AGENTS.md`、`HANDOFF.md`、`CHANGELOG.md`、`docs/DEVLOG.md` 与 `.gitignore`。

### Fixed
- **消除 Linux BLAS 推理尾延迟尖峰**：在 `deploy_blind_spin_real.py` 导入 NumPy 前锁定单线程 `OMP/OPENBLAS/MKL`，真机推理最大耗时由 `14.05 ms` 降至 `0.315 ms`（`p95 = 0.139 ms`），5 轮实测 5000/5000 拍严格 `0` 超时（`dt_max = 20.62–20.78 ms`）。
- **修正 XHand SDK 温度寄存器误判**：识别 `finger_state[].temperature` 为 16 位原始 ADC 值，改用 `sensor_data[].calc_temperature` 监测真实指尖摄氏度，并增加未上电 `mode=3` 前熔断不触发归位保护。
- **对齐 M1 资产校验脚本**：更新 `scripts/verify_xhand_right_asset.py` 适配 `cup_2` 初态与 `GPU_implicitfast_200Hz` 求解器，全套自动检查 100% PASS。

### Known Issues (Documented in `docs/DEVLOG.md`)
- **`PIT-013` / `PIT-014`**：实机魔方首测暴露 XHand 1 拇指黑色硅胶触觉垫下沿外凸台阶（2–3 mm）与下方 `J02` 金属铰链凹槽（4–5 mm）极易钩挂魔方锐棱与块缝，叠加固件 `tor_max=500` 非 500 mA 硬上限引发 `J01` 蓄力至 `1741–2000 mA` 脱扣弹飞至手腕不可达区，随后盲转策略维持 `1.3 Hz` 空转极限环。已制定换用 58 mm 圆角一体方块 + 凹槽过渡贴片 + 支架前倾 `5°–8°` + 视觉闭环治本方案。

---

## [0.3.0] - 2026-12-23

### Added
- **M3 纯 RL 单轴盲转任务框架**：
  - 构建可复用 MDP 积木 `src/xhand_reorient/tasks/common/{actions,cage,curriculums,events,math_utils,metrics,observations,rewards}.py` 与 `src/xhand_reorient/rl/runner.py`；
  - 注册基线任务 `XHandRight-BlindSpinZ-50Hz` 及 4 组受控消融任务（`NoQposErr`、`NoJerk`、`NoDelayFricDR`、`NoPalmDetach`）；
  - 新增训练包装 `scripts/train_xhand.py`、GPU/CPU 500 Hz Sim2Sim + EGL 渲染评测脚本 `scripts/eval_blind_spin.py` 与用户手写 PPO 实战骨架 `scripts/mini_ppo_practice.py`。
- **`EXP-001 v3` 基线训练与 CPU 500 Hz Sim2Sim 验收通过**：
  - 4096 envs × 1000 iter（196.6M 步）零 NaN 收敛，GPU 名义 `5.44 圈/20 s`（90.6% 存活），GPU 全 14 项 DR `4.25 圈/20 s`（78.1% 存活），独立 CPU 500 Hz `implicitfast` Sim2Sim **`6.251 圈/20 s`（`1000/1000` 步，0 掉落）**，归档于 `data/eval/exp001/`。

### Fixed
- **`PIT-010`（接触 Nyquist 失稳）**：将 GPU 物理子步从 `100 Hz Euler` 升级为 **`200 Hz implicitfast (dt=0.005 s, decimation=4)`**，统一手/块 `solref="0.02 1.5", priority="1"`，静止弹跳 `off_sq` 由 `2.05` 降至 `0.0006`（降幅 >3000×）。
- **`PIT-011`（掌根局部最优冻结）**：升级为五指等距指尖杯初态 `cup_2`（`t0Pen = 0.00 mm`），调优 `action_scale=0.75` 与 `torque=-0.3`。
- **`PIT-012`（噪声作弊与确定性锁死）**：`angvel_z=+25 / cage=-50`，移除盲转随机速度踢击，升级 `GRU(256)+MLP(512,256,128)`、`gamma=0.995`、`T=48`、`entropy_coef=0.0005` 且封顶 `std_range=(0.10, 0.80)`，CPU Sim2Sim 从 `0.17 圈` 跃升至 **`6.25 圈`**。
- 修复 `cage.py` 在 `mjlab` 优化 `body_ids` 为 `slice(None)` 时的下标异常，及 `eval_blind_spin.py` 跨 batch 维度切换前清零 GRU 隐状态。

---

## [0.2.0] - 2026-12-22

### Added
- **M2 真机 50 Hz 执行器 System ID 工具链与标定结果**：
  - 新增五阶段正交无碰撞 50 Hz 激励生成器 `src/xhand_reorient/sysid/excitation.py`、真机安全采数脚本 `scripts/sysid_collect_xhand_right.py` 与五指耦合链 SciPy TRF 离线拟合器 `scripts/sysid_fit_xhand_right.py`；
  - 完成三档真机实测（`80/0/400`、`150/20/500`、`130/120/500`）并归档至 `data/sysid/`，锁定 **`mode=3, kp=130, ki=0, kd=120, 500 mA`** 与闭环延迟 **`20.0 ms`**，留出验证 RMSE **`10.56 mrad`**（500 Hz）/ `11.32 mrad`（100 Hz Euler），已回写 `xhand_right_constants.py` 与 `model.xml`。

### Fixed
- **`PIT-008 / PIT-009`**：暴露并规避 MORLA 默认 `80/0/400` 下 `J03 index_bend_joint` 静摩擦堵死问题；记录 `J00` `-18 mrad` 重力/线束偏置与 `J03 > +0.15 rad` 阻力陡增，并在动作层引入 `J03 <= +0.20 rad` 硬钳。

---

## [0.1.0] - 2026-12-22

### Added
- **M0 双端基准压测**：验证 XHand RS485 `send_command + read_state(False)` 单事务 `10.20 ms`（50 Hz `0/150` 超时，`PIT-005/006`）；打通 GPU 机隔离 `uv` `mjlab` 环境，实测 XHand M1 8192 并行达 `103.9k` 50 Hz steps/s（`PIT-007`）。
- **M1 独立 XHand 1 右手 RL 资产**：
  - 新增 `scripts/build_xhand_right_rl_mjcf.py`、`scripts/verify_xhand_right_asset.py`、`scripts/view_xhand_right_interactive.py`、`src/xhand_reorient/assets/{xhand_right_constants,xhand_right_cfg}.py`；
  - 生成轻量级 `assets/robots/xhand_right/model.xml`（SDK 0..11 严格排序、24 视觉 STL、19 硬胶囊 + 7 触觉垫 + 掌心凸包、12 site、7 组固定基座近端 `<exclude>`，修复 `PIT-001..004`），指尖工作面贴合中位误差 `0.71 mm`，锁定 `58 mm / 60 g` 基准方块。
