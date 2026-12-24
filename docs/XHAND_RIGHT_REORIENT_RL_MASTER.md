# XHand 右手 Cube Reorient & 人类遥操轨迹 RL 训练与 Sim2Real 实机部署总控文档（V2.3）

> **文档角色**：本项目唯一真理源（Living Master Document）。后续所有**资产方案、MDP 设计变更、System ID 实测数据、人类遥操数据集、训练/消融实验、Sim2Sim/真机测试记录、踩坑排查与阶段验收**，均持续更新至本文档，一切开发严格以本文档当前阶段为准。
>
> **核心学习原则（防“AI 一键代写假学习”）**：
> - 工程胶水（脚本脚手架、日志绘图、ROS2 封装）可由 AI 加速；
> - **关键决策、核心 MDP 配置、消融分析与实机归因**必须由人主导并留痕；
> - 沿用 MORLA 工程铁律：**改参数先看生效、查问题先留日志、数值给实测、仿真通过 ≠ 实机验收通过**。

---

## 0. 项目状态看板（Dashboard）

- **文档版本**：**V2.3（Phase 1 M3 完成 `EXP-001 v3` ONNX 导出 `1.19e-6` Parity、58mm 方块 STL + A4 Tag 贴纸制作，并开展 `DEPLOY-001` 首次真机 1+5 轮 50Hz 闭环实测：软硬件 0 超时跑通 0.92–0.97 Hz 周期步态，同时实机暴露并定位 `PIT-013 / PIT-014` 拇指硅胶台阶+铰链凹槽卡角弹飞至手腕问题）**
- **最后更新**：2026-12-23
- **目标硬件**：RobotEra **XHAND 1 右手（12 主动自由度 + 5×120 三轴指尖触觉）** + **Orbbec Gemini 335**（M6 视觉追踪）+ **Meta Quest 3**（M7–M8 MORLA 遥操采集）
- **参考范本**：[`wuji-technology/wuji-mjlab`](https://github.com/wuji-technology/wuji-mjlab)（`WujiHand2_Reorient_50Hz` + `pen_spin` 人类轨迹追踪范式）+ [`ruoyiqiao/mjlab_hand`](https://github.com/ruoyiqiao/mjlab_hand)（XHand 多任务参考）+ 本机 MORLA `Quest 3 + CausalGeoRT / DexPilot` 遥操链路
- **目标框架**：`mjlab`（MuJoCo Warp GPU 并行训练）+ `rsl-rl`（PPO + Asymmetric Actor-Critic + M7 AMP / M8 Residual Tracking）+ MORLA ROS 2 / ONNX 实机部署链路
- **当前所处阶段**：`M0 / M1 / M2 均已验收通过；M3 EXP-001 v3 已通过 ONNX/NumPy 1.19e-6 Parity、双后端 CPU 500Hz Sim2Sim（6.26–6.30 圈/20 s），并完成 DEPLOY-001 首次真机 50 Hz 闭环（1 轮空手 + 5 轮实体魔方，2000+ 拍严格 0 超时、0 限幅、稳定跑出 0.92–0.97 Hz 周期步态）；同时实机定位了 PIT-013/014（拇指硅胶指腹下沿凸台 + J02 铰链凹槽钩挂魔方棱角 -> J01 蓄力 2000 mA 脱扣弹飞至手腕不可达区并盲转空挥）。下一步：换上刚打印的 58 mm R3.0 光滑一体方块 + 拇指凹槽柔性顺滑过渡贴片复测 DEPLOY-001b，再推进 M3 消融/手写 PPO 及 M4/M6 视觉闭环。`

### 阶段总览与验收门禁（V2.1：Phase 1 纯 RL M0–M6 → Phase 2 遥操与进阶 M7–M9）

| 阶段 | 所属期 | 名称 | 核心产出 | 验收门禁（必须有实测证据） | 状态 |
| :-: | :-: | :--- | :--- | :--- | :-: |
| **M0** | Phase 1 | 环境打通与前置对齐 | GPU 机隔离 `.venv`（`mjlab`+`mujoco_warp 3.11`+`torch 2.7.1+cu128`）、RS485 真实吞吐/RTT 压测、硬件清单冻结 | 真实 XHand M1 资产 RTX 3090 8192 并行达 `103.9k` 50Hz steps/s + `mjlab` 冒烟 `1.02M` steps/s + RS485 50Hz 实测 `0/150` 超时（详见 §7.0A） | ✅ 已完成 |
| **M1** | Phase 1 | XHand 右手 RL 资产重构 | 独立仓 `Desktop/xhand-reorient-mjlab/` + `assets/robots/xhand_right/model.xml`（胶囊碰撞 + 掌心凸包 + 12 site）+ `EntityCfg`/验证/交互查看工具 | 零编译警告、零非法自碰撞、胶囊中位误差 `0.71–1.36 mm`、50–60mm 方块零初始穿模双求解器稳落掌心（详见 §7.0B） | ✅ 已完成 |
| **M2** | Phase 1 | 真机执行器 System ID | 3 档真机 50Hz 五阶段采集（`80/0/400`、`150/20/500`、`130/120/500`）+ 12 关节 `(kp, kv, armature, frictionloss, forcerange, delay)` 拟合表并回写 `model.xml` | 锁定 `mode=3, kp=130, ki=0, kd=120, 500 mA`；留出集 RMSE **`10.56 mrad`**（500Hz）/ **`11.32 mrad`**（100Hz Euler），远低于 `30 mrad` 门禁；实测闭环延迟 **`20 ms`（1 拍）**（详见 §7.1） | ✅ 已完成 |
| **M3** | Phase 1 | 纯 RL 任务 v0：单轴掌内盲转 | `XHandRight-BlindSpinZ-50Hz` 36D GRU 策略 + ONNX 导出 + 5 组消融 + **手写 ~200 行 PPO** + **首次真机盲转闭环** | 仿真稳定连转且无作弊 + ONNX Parity `<1e-5` + 真机首次闭环验证并定位物理卡角问题（详见 §7.3 / `PIT-013..014`）；待换 58mm 圆角方块+防卡处理复测、消融与手写 PPO | 🟡 进行中（Sim2Sim `6.26圈` + ONNX `1.19e-6` + 真机首测完成并定位 `PIT-013/014`） |
| **M4** | Phase 1 | 纯 RL 任务 v1：全 $SO(3)$ Cube Reorient | `XHandRight-Reorient-50Hz` 45D GRU Actor + Privileged Critic + 动态 Cage + 分区软接触 DR + 外力冲击课程 | 全量 DR + 2% 视觉故障评测下：单回合（50s）平均连续达标 ≥ 15 次、存活 > 2000 步、力矩饱和率 < 5% | ⬜ 待启动 |
| **M5** | Phase 1 | Sim2Sim 交叉验证与 Deploy Parity 审计 | CPU 500Hz `implicitfast` 复验 + `policy.onnx`（含 GRU 状态）校验 + 独立 NumPy 500 帧部署侧 Parity 校验 | Sim2Sim 达标率不崩塌 + PyTorch vs ONNX `< 1e-5` + 训练/部署单帧推理误差 `< 1e-4` | ⬜ 待启动 |
| **M6** | Phase 1 | 视觉闭环与纯 RL 实机部署验收 | 支架 `tag36h11` + 58mm 方块 24 枚 `DICT_4X4_50` + Gemini 335 视觉追踪 + MORLA `PolicyLease` 50Hz 实机闭环 | **纯 RL 全链路闭环验收**：实机连续成功完成 ≥ 5 次任意随机目标翻面并稳态保持 1s，附录像 + JSONL 遥测报告 | ⬜ 待启动 |
| **M7** | Phase 2 | 人类遥操轨第一站：一步到位配对采数 + AMP 先验 | 复用 M6 已打通的 Gemini 335 + MORLA Quest 3 一次采集含物体 6-DOF 的完整 `clip.npz` + MuJoCo 清洗 + **AMP 风格判别器 & Demo-RSI** | 与 M3–M6 纯 RL 仿真/真机基线严格 A/B 对照：步态自然度、力矩/Jerk 能量、收敛速度与真机稳态表现定量入档 §7.1B/§7.2 | ⬜ 规划中 |
| **M8** | Phase 2 | 人类遥操轨第二站：配对轨迹 Residual Tracking RL | 基于 M7 完整手物配对 `clip.npz`，复刻 `wuji-mjlab/pen_spin` 范式（`TrajectoryGroup` + 自适应采样 + 手物 RSI + 残差动作 $q_{\text{ref}}(t)+\Delta a$），扩展至花式翻块 / 转笔 / 拧螺丝 | 至少 1 项人类示范高难技能仿真成功率 ≥ 85% 并在真机复现，且 Residual RL 抗扰显著优于开环轨迹回放 | ⬜ 规划中 |
| **M9** | Phase 2 | 进阶创新：5×3 指尖触觉 + 人类先验抗遮挡融合 | 接入 XHand 独有 5×3 指尖触觉合力（15D，对齐 `calc_force`）+ 0.5–1.5s 重度视觉黑屏训练 | 正常/部分遮挡/1 秒黑屏/未知摩擦四场景定量对照（M6 纯视觉 RL vs M7 +AMP vs M9 触觉+AMP），论文级实机数据归档 | ⬜ 规划中 |

---

## 1. 本地 MORLA 资产体检与开源 XHand RL 资产对比决策

### 1.1 MORLA 本机现有资产体检结果（2026-12-22 实查）

本机 `<MORLA_ROOT>` 中存在两套截然不同的 XHand 描述文件，体检结论如下：

| 资产路径 | 来源与用途 | 关键体检发现 | 能否直接用于 RL |
| :--- | :--- | :--- | :---: |
| `src/robots/xhand/xhand_description/urdf/xhand/xhand_right.urdf`<br>（`src/robot_description/urdf/xhand/xhand_right.urdf` 同哈希副本） | 源自 `xhand_retargeting`，纯运动学重定向版 | 1. **完全没有 `<visual>` 和 `<collision>` 标签**（无任何几何体）；<br>2. 所有关节写死 `<dynamics damping="1" friction="1"/>`（1 N·m 静摩擦大于远端关节 0.4 N·m 最大力矩，物理上会直接锁死）；<br>3. 属于旧坐标版本（手指朝 `-Z`，`xhand_right.yaml` 需打 `index_bend_sign: -1.0` 补丁）；<br>4. 仅作 Retargeting 历史兼容。 | ❌ **严禁用于 RL** |
| `src/robots/nero/xnero_workstation_description/urdf/nero/xhand_nero_description.urdf`<br>+ `meshes/nero/right_hand/*.stl`<br>+ `mjcf/xnero/xnero_dual.xml` | 源自 `xnero` 工作站描述，已与真机驱动及触觉点云核对 | **优点（极高价值）**：<br>1. 12 关节名称、顺序、限位（核对自手册 v1.3）、轴向（含 `index_bend` 轴 `-1 0 0`）与真机 `xhand_adapter` / `xhand_control_ros2` **100% 同源对齐**；<br>2. 本地自带完整右手各指节高精 STL 网格；<br>3. 已完成 600 点右手触觉标定（贴合误差 0.32–0.37mm）与 5 个 `pad_right_*` site 坐标及 Mooney-Rivlin 硅胶等效弹性（`E ≈ 0.696 MPa`）。<br><br>**不能直接丢进 GPU RL 的 3 个原因**：<br>1. 绑定了双 Nero 机械臂 + 左手 + T 支架；<br>2. 内嵌 **600 个 0.5mm 触觉微球碰撞体** + 原始高面数 STL 碰撞，在 `mjlab`（MuJoCo Warp, 4096–8192 并行）下会造成接触对爆炸、极慢、易出退化接触 NaN、且无法做胶囊尺寸 DR；<br>3. `make_xnero_mjcf.py` 里默认执行器参数（`kp=5, kv=0.1, force=0.5`）未做真机辨识。 | ⚠️ **不可原样直用，但必须作为重构 RL 资产的唯一运动学/视觉真理源** |

### 1.2 开源社区 XHand RL 资产调研与选型决策

| 开源项目 | 特点与参考价值 | 风险 |
| :--- | :--- | :--- |
| **[`ruoyiqiao/mjlab_hand`](https://github.com/ruoyiqiao/mjlab_hand)** | 原生基于 `mjlab` / MuJoCo Warp 支持 XHand（资产源自 DexScrew / RobotEra），可直接参考其 `EntityCfg`、碰撞体简化和任务注册写法 | 不同批次/来源的 XHand URDF 存在坐标系、零位符号（如 `index_bend` 方向）或外壳厚度的细微差异，直接照搬训练后上自己真机容易出现隐蔽 Sim2Real Gap |
| **[`fangxu-robotics/xhand-tactile-reorientation`](https://github.com/fangxu-robotics/xhand-tactile-reorientation)** | 基于 Isaac Lab 的 XHand 触觉引导物体重定位，可重点参考其触觉表征、物体尺寸与奖励设计 | 基于 Isaac Lab (PhysX) + STAR1 抽取模型，非 MuJoCo 资产 |
| NVIDIA GEAR / DexUMI (`xhand_right.urdf`)、`dex-urdf` | 通用社区 URDF 与网格参考 | 同样无 System ID、无胶囊覆盖、未经本机固件核对 |

### 1.3 最终资产决策（ADR-001）

- **不从网上盲目替换未知来源的 URDF，也不直接使用 `xhand_right.urdf` 或 `xnero_dual.xml`。**
- **正确方案**：在 **M1** 编写可复现构建脚本 `build_xhand_right_rl_mjcf.py`，以本地 **`xhand_nero_description.urdf` 的右手子树 + `meshes/nero/right_hand/`** 为唯一运动学与视觉真理源，参考 `wuji-mjlab`（`hand2_overrides.py`）和 `mjlab_hand` 的做法，生成独立轻量单右手 RL 资产 **`xhand_right_rl.xml`**：
  1. 剥离机械臂与左手，保留干净的 `right_mount -> right_hand_link -> 5 指 12 自由度` 树；
  2. 彻底清理退化惯量（复用 `prep_xnero_sim_urdf.py` 的正定化校验逻辑）；
  3. **视觉与碰撞严格分离**：Visual 保留原始 STL（`group=1, contype=0, conaffinity=0`）；Collision **移除 600 个微球**，为指节和指尖构建拟合原始 STL 的**胶囊体（Capsule）+ 手掌凸包/盒体组合**（`group=3, contype=1, conaffinity=1`），并在 `mjlab` 中支持胶囊尺寸 DR 与分区 `solref`/`solimp` 软接触 DR；
  4. 显式添加 5 个指尖 `site`（`right_finger[1-5]_tip`，坐标直接对齐已核对的 `pad_right_*` 质心与末端）、1 个掌心基准 `site`、以及 1 个与真机 3D 打印夹具对齐的 **`right_wrist_tag` site**；
  5. 未来进入 **M9（触觉增强与人类先验融合）** 时，直接在指尖碰撞体/site 上挂 `mjlab` `ContactSensor` 读 5 组 3D 合力（对齐真机 `XHandStateArray.sensor_states[].calc_force`），无需开启 600 微球即可高效并行训练。

---

## 2. XHand 右手（12-DOF）硬件契约与 WUJI（20-DOF）差异分析

### 2.1 真机 12 关节唯一契约（核对自 `xhand1_manual_limits.json` / `xhand_adapter_right.yaml` / `xnero_dual.xml`）

> 所有训练、ONNX 导出、ROS2 部署节点必须严格使用以下 0–11 索引顺序，禁止隐式按字母排序。

| ID | 标准关节名（无前缀） | MJCF/URDF 全名 | 旋转轴（`xnero` 系） | 限位（deg） | 限位（rad） | 规格峰值力矩 | 说明 |
| :-: | :--- | :--- | :---: | :---: | :---: | :-: | :--- |
| 0 | `thumb_bend_joint` | `right_hand_thumb_bend_joint` | `0 0 -1` | `[0, 90]` | `[0.0000, 1.5708]` | 1.1 N·m | 拇指对掌外展 |
| 1 | `thumb_rota_joint1` | `right_hand_thumb_rota_joint1` | `1 0 0` | `[-60, 90]` | `[-1.0472, 1.5708]` | 1.1 N·m | 拇指近端屈伸 |
| 2 | `thumb_rota_joint2` | `right_hand_thumb_rota_joint2` | `1 0 0` | `[0, 90]` | `[0.0000, 1.5708]` | 0.4 N·m | 拇指远端屈伸 |
| 3 | `index_bend_joint` | `right_hand_index_bend_joint` | `-1 0 0` | `[-5, 17]` | `[-0.0873, 0.2967]` | 0.4 N·m | 食指侧摆（唯一有侧摆的非拇指） |
| 4 | `index_joint1` | `right_hand_index_joint1` | `0 1 0` | `[0, 110]` | `[0.0000, 1.9199]` | 1.1 N·m | 食指近端屈伸 |
| 5 | `index_joint2` | `right_hand_index_joint2` | `0 1 0` | `[0, 110]` | `[0.0000, 1.9199]` | 0.4 N·m | 食指远端屈伸 |
| 6 | `mid_joint1` | `right_hand_mid_joint1` | `0 1 0` | `[0, 110]` | `[0.0000, 1.9199]` | 1.1 N·m | 中指近端屈伸（无侧摆） |
| 7 | `mid_joint2` | `right_hand_mid_joint2` | `0 1 0` | `[0, 110]` | `[0.0000, 1.9199]` | 0.4 N·m | 中指远端屈伸 |
| 8 | `ring_joint1` | `right_hand_ring_joint1` | `0 1 0` | `[0, 110]` | `[0.0000, 1.9199]` | 1.1 N·m | 无名指近端屈伸（无侧摆） |
| 9 | `ring_joint2` | `right_hand_ring_joint2` | `0 1 0` | `[0, 110]` | `[0.0000, 1.9199]` | 0.4 N·m | 无名指远端屈伸 |
| 10 | `pinky_joint1` | `right_hand_pinky_joint1` | `0 1 0` | `[0, 110]` | `[0.0000, 1.9199]` | 1.1 N·m | 小指近端屈伸（无侧摆） |
| 11 | `pinky_joint2` | `right_hand_pinky_joint2` | `0 1 0` | `[0, 110]` | `[0.0000, 1.9199]` | 0.4 N·m | 小指远端屈伸 |

- **MORLA 实机控制现有参数**（`xhand_adapter_right.yaml`）：`mode=3`（力位混合/位置伺服）、`kp=80.0`、`ki=0.0`、`kd=0.0`、`effort_limit_ma=400.0`、`command_timeout_s=0.5`、`require_armed=true`；标准控制话题 `/right_hand/joint_commands`（`JointState`），原生状态话题 `/right_hand/driver/xhand_state`（`XHandStateArray`，含 `position`、电流 `effort`、`temperature`、`error_code` 及 5 指触觉 `raw_force`/`calc_force`）。
- **整手硬件能力**：最高约 **83 Hz** 整手闭环控制（EtherCAT/RS485），完全满足 **50 Hz** 策略控制频率（`step_dt = 0.02s`）。

### 2.2 XHand (12-DOF) vs WUJI Hand 2 (20-DOF) 关键力学差异与对策

| 维度 | WUJI Hand 2（20-DOF） | XHand 1（12-DOF） | 必须做出的针对性设计调整 |
| :--- | :--- | :--- | :--- |
| **侧摆自由度** | 五指皆有侧摆 | **仅拇指 + 食指**（中/无名/小指只有平面屈伸） | 1. 绕掌面法向（Yaw）旋转更依赖**拇指拨推 + 食指侧摆 + 其余三指高度差托滚**；<br>2. **不可盲目照搬 `wuji-mjlab` 的 `palm_detach` 高权重**：12-DOF 在某些换指瞬间可能需要短暂借助掌心/近端指节稳定过渡，建议早期消融测试 `palm_detach` 权重（`0.0` vs `0.2` vs `0.5`）。 |
| **指节数与手掌尺寸** | 每指 3 节屈伸 | 每指 2 节屈伸，整手长 191mm、宽 94mm（成人手尺寸） | **方块尺寸是成败关键！** 太小易从缺少侧摆的中/无名/小指缝掉落；太大拇指对掌包不住。**首推边长 55–60 mm（含 3–5 mm 倒角）、质量 50–70 g 的 3D 打印中空方块**，先在 M1 仿真做工作空间包络检查再打印实物。 |
| **驱动与传感** | 20 关节无标配 3D 触觉阵列 | 齿轮反驱阻尼小（≤0.1 N·m）、支持在线读电流 + **5×120 3D 触觉** | M2 的 System ID 必须锁定真机实跑的 `(kp, kd, effort_limit_ma)` 档位；M9 可直接把 5×3 `calc_force` 接入策略作为超越 `wuji-mjlab` 的核心研究改进点。 |

---

## 3. 端到端完整技术路线 V2.1（Phase 1 纯 RL 全链路 M0–M6 → Phase 2 遥操轨迹 RL & 进阶 M7–M9）

> **V2.1 路线核心思想（先纯 RL 跑通全链路，再叠加人类遥操轨迹 RL）**：
> 1. **Phase 1 — 纯 RL 从仿真到真机完整闭环（M0 → M6）**：不分散精力，先把资产（M1 ✅）、真机 System ID（M2 ✅）、无视觉盲转 + 消融 + 手写 PPO（M3）、全 $SO(3)$ Reorient（M4）、Sim2Sim/ONNX/Deploy Parity（M5）一直做到 **Gemini 335 视觉闭环 + XHand 真机连续翻面验收（M6）**，彻底吃透纯 RL 全流程并立住干净的纯 RL 仿真与真机基线；
> 2. **Phase 2 — 人类遥操轨迹 RL 升级与通用技能拓展（M7 → M9）**：
>    - **天然工程红利**：进入 M7 时，M6 的 **Gemini 335 + 24-ArUco 视觉追踪系统已标定跑通**，因此复用本机 MORLA `Quest 3 + CausalGeoRT / DexPilot` 遥操采集时，**一步到位**就能录到带精确 `object_pose_tag(7)` 的完整手物配对 `clip.npz`，无需分两次重复采集；
>    - **M7（AMP 风格先验 + Demo-RSI）**：直接与 M3–M6 纯 RL 实机基线做严格 A/B 对比，量化验证人类步态先验对自然度、能耗与鲁棒性的真实增益；
>    - **M8（Residual Tracking RL，复刻 `wuji-mjlab/pen_spin`）**：直接基于完整手物配对 `clip.npz` 解锁花式翻方块 / 转笔 / 拧螺丝等通用灵巧技能；
>    - **M9（5×3 指尖触觉 + 人类先验）**：形成纯视觉 RL（M6）vs +AMP（M7）vs 触觉+AMP（M9）的论文级抗遮挡对照。

```text
  ═══════════════════════════ Phase 1：纯 RL 完整闭环（M0 → M6） ═══════════════════════════
  [已完成 ✅]  M0 (双端实测+GPU) ──▶ M1 (胶囊资产) ──▶ M2 (真机 SysID: kp=130/kd=120/500mA, delay=20ms)
                                                               │
                                                               ▼
                                          [M3 纯 RL 任务 v0：单轴掌内盲转]
                                          BlindSpinZ 36D GRU + 5 组消融
                                          + 手写 ~200 行 PPO + 首次真机闭环
                                                               │
                                                               ▼
                                          [M4 纯 RL 任务 v1：全 SO(3) Reorient]
                                          45D GRU + 动态 Cage + 分区软接触 DR
                                                               │
                                                               ▼
                                          [M5 Sim2Sim & Deploy Parity 审计]
                                          CPU 500Hz implicitfast + ONNX + 500 帧对齐
                                                               │
                                                               ▼
                                          [M6 Gemini 335 视觉闭环 & 真机验收]
                                          58mm 24-ArUco 方块实机连续翻面 ≥ 5 次
                                          ★ 纯 RL 端到端闭环达成，同时就绪高精度物体追踪 ★
                                                               │
  ═══════════════════════ Phase 2：人类遥操轨迹 RL & 研究进阶（M7 → M9） ═══════════════════════
                                                               ▼
                                          [M7 人类遥操 RL 第一站：采数 + AMP]
                                          Quest 3 + MORLA + M6 视觉 一步到位录完整 clip.npz
                                          -> MuJoCo 清洗 -> AMP + Demo-RSI（与 M3–M6 严格 A/B）
                                                               │
                        ┌──────────────────────────────────────┴──────────────────────────────────────┐
                        ▼                                                                             ▼
        [M8 人类遥操 RL 第二站]                                                        [M9 进阶创新：触觉 + 人类先验]
        Residual Tracking RL (wuji pen_spin 范式)                                      5×3 指尖触觉(15D) + 重度遮挡 DR
        q_target = q_ref(t) + Δa + 手物 RSI + 自适应采样                               纯视觉(M6) vs +AMP(M7) vs +触觉(M9)
        (方块花式技巧 / 转笔 / 拧螺丝通用技能底座)
```

---

### M0 – M2：基础环境、XHand 资产与真机 System ID（✅ 均已验收通过）

- **M0（✅ 2026-12-22）**：完成双端实测与框架就绪——`xhand-robot` 上 XHand 右手 RS485 `send_command + read_state(False)` 实测 `10.20 ms`（50 Hz 零超时，锁定 `ADR-004`）；`haining14`（RTX 3090 GPU 2，`CUDA_VISIBLE_DEVICES=2`）建好隔离 `uv` 环境，真实 M1 XHand 8192 并行达 `103,944` 50Hz RL steps/s（详见 §7.0A）。
- **M1（✅ 2026-12-22）**：在独立仓 `<REPO_ROOT>/` 基于 `xhand_nero_description.urdf` 构建轻量单右手 `model.xml`（四指双胶囊 + 拇指 3 胶囊平顶枕垫 + 掌心凸包 + 12 site，剔除 600 微球），指尖工作面贴合中位误差 `0.71 mm`，锁定 `58 mm / 60 g` 推荐方块（`ADR-006/007`，详见 §7.0B）。
- **M2（✅ 2026-12-22）**：完成三档物理真机 50 Hz 五阶段正交激励采集与耦合动力学拟合，暴露并规避 MORLA 默认档位 `J03` 静摩擦堵死风险，正式锁定 **`mode=3, kp=130, ki=0, kd=120, 500 mA`** 与 **`delay = 20 ms`（1 拍）**，留出验证 RMSE **`10.56 mrad`（500Hz）/ `11.32 mrad`（100Hz Euler）** 并已回写 `model.xml`（`ADR-009`，详见 §7.1）。
  - *同步提醒*：启动 M3 训练前，须将本地已回写 M2 参数的最新 `xhand_right_constants.py` 与 `model.xml` 同步至 `haining14:~/xhand-reorient-mjlab/`。

---

### M3：纯 RL 任务 v0 —— 单轴掌内盲转基线 + 5 组消融 + 手写 PPO + 首次真机闭环

- **目标**：不依赖相机，先在 M2 精确物理上训出 12-DOF XHand 绕掌法向（Z 轴）连续旋转方块的纯 RL 基线，**完成首次真机闭环**，并通过手写 PPO + 5 组消融建立扎实底层直觉。
- **核心任务**：
  1. **代码搭建与基线训练**（规格冻结于 §4.1）：在 `xhand-reorient-mjlab` 中注册 `XHandRight-BlindSpinZ-50Hz`（36D GRU Actor + 103D Privileged Critic + `JointPositionOffsetEMAAction` + 20 ms 延迟队列 + M2 中心 DR），在 RTX 3090 GPU 2 上完成基线训练（`EXP-001`）；
  2. **【本人必做学习项】手写 ~200 行精简 PyTorch PPO**（独立脚本 `scripts/mini_ppo_practice.py`）：不依赖 `rsl-rl`，亲手实现 `RunningMeanStd`、Gaussian `ActorCritic`、`compute_gae`（含 `time_out` 截断 bootstrap）、Clipped PPO + Value Clip + KL 诊断 5 个核心模块，在简单连续控制环境跑通并验证 5 个经典深坑；
  3. **【本人必做 5 组消融实验（逐项记入 §7.2）】**：
     - `EXP-002`：去掉 `qpos_error` 观测（36D → 24D）$\rightarrow$ 观察盲转收敛速度与抗滑移能力变化；
     - `EXP-003`：去掉 `action_hf`（Jerk 惩罚置 0）$\rightarrow$ 对比仿真录像的高频震荡与电机力矩毛刺；
     - `EXP-004`：去掉 M2 辨识的 `20 ms` 延迟队列与摩擦/力矩 DR $\rightarrow$ 量化 Sim2Sim 掉分幅度；
     - `EXP-005`：对比 `palm_detach ∈ {0.0, 0.2, 0.5}` 与方块边长 `{54, 58, 60} mm` 对 12-DOF 转速、掉落率及换指步态的影响；
  4. **首次真机无视觉闭环试跑**：先导出 `policy.onnx` 过基础 Sim2Sim/Parity 校验，再按 `ADR-009` 档位（`kp=130, kd=120, 500 mA`）与安全上机流程让实体 XHand 掌内盲转实物方块（哪怕先转 1–2 圈），慢放录像定位首个真实 Sim2Real Gap。
- **验收门禁**：基线稳定连转且无作弊 + 5 组消融量化数据入档 §7.2 + 手写 PPO 跑通 + 真机首次闭环零过流/零报错并归档日志。

---

### M4：纯 RL 任务 v1 —— 对标 `wuji-mjlab` 的全 $SO(3)$ Cube Reorient（50Hz GRU）

- **目标**：完整复现 `wuji-mjlab` 的 50 Hz `Reorient` 范式，在 12-DOF XHand 右手上用纯 RL 实现任意随机 3D 目标姿态连续翻面与 1 秒稳态保持。
- **核心设计**（详细规格见 §4.2）：
  - **50Hz 控制（`dt=0.01s, decimation=2`）+ 1 层 GRU(256) Actor（45D Obs）+ MLP Privileged Critic**；
  - 全部视觉量统一在 **`right_wrist_tag` 坐标系** 下，训练期注入 `2%` 视觉离群值/随机 $SO(3)$ 故障；
  - 完整保留并针对 M2 SysID 校准：`JointPositionOffsetEMAAction`（含 `20 ms` 延迟与 `1–2` 拍延迟 DR）、`InHandReorientCommand`（阈值 `0.2 rad`、连续 13 步触发成功、50 步 = 1s 保持后切新目标）、动态掌心 AABB 笼子、指尖触觉硅胶区分区 `solimp` DR、`adaptive_episode_curriculum` 自适应外力冲击课程。
- **验收门禁**：全量 DR + 2% 视觉故障评测下，单回合（50s / 2500 步）平均连续达标目标数 **≥ 15 次**、平均存活步数 **> 2000 步**、关节力矩饱和率 **< 5%**、动作平滑无肉眼高频抖动。

---

### M5：Sim2Sim 交叉验证与 Deploy Parity 离线审计

- **目标**：上真机前离线消灭 80% 的低级代码 Bug、引擎近似作弊与硬件越界风险。
- **执行任务**：
  1. **ONNX 导出与 GRU 隐状态校验**：导出含 `(obs, h_in) -> (action, h_out)` 的 `policy.onnx`（参考 `wuji-mjlab` `validate_recurrent_onnx.py`），核对 PyTorch vs ONNX Runtime 连续 200 步最大误差 **`< 1e-5`**；
  2. **高精度 CPU MuJoCo Sim2Sim 验证**：把 `policy.onnx` 放入 `timestep=0.002s, implicitfast` 的 CPU MuJoCo，验证策略并非钻 GPU `Euler 100Hz` 近似的空子；
  3. **部署侧单帧 Parity 检验**：用独立 NumPy `ObsAssembler` + `ActionPostprocessor` 回放仿真录制的 500 帧状态，核对每步 `obs(45)` 与 `q_target(12)` 和 `mjlab` 训练环境一致（最大误差 **`< 1e-4`**）；
  4. **动力学安全包络体检**：统计 2500 步 Sim2Sim 回放的峰值力矩饱和率、二阶差分 Jerk、关节超限率与指尖接触力，确认完全满足 `ADR-009` 真机 `500 mA` 安全余量。
- **验收门禁**：ONNX 校验、CPU Sim2Sim 达标率、Deploy Parity 误差与安全包络报告全部 PASS 并入档 §7.3。

---

### M6：Gemini 335 视觉标定与纯 RL 全 $SO(3)$ Reorient 真机 50Hz 闭环验收（Phase 1 里程碑）

- **目标**：在物理 XHand 右手上稳定复现纯 RL 连续 $SO(3)$ Cube Reorient，完成 **Phase 1 纯 RL 从仿真到真机的完整闭环**。
- **硬件与视觉准备**（详细方案见 §5.2）：
  1. **桌面固定支架 + 腕部 `tag36h11 (ID=0)` 基准码**：从支架 CAD 导出精确 `T_hand_tag`，刚性粘贴；
  2. **58 mm / 60 g 3D 打印方块 + 6 面 × 4 枚 ArUco `DICT_4X4_50 (ID=0..23)`**：哑光贴纸 + 游标卡尺核准尺寸，写入 `cube_tags.json`；
  3. **Orbbec Gemini 335**：10 分钟实测对比 RGB 60fps vs 关散斑全局快门 IR 60–90fps，输出 `T_tag_cube` 并经 $SO(3)$ 切空间卡尔曼滤波 + 位置 EMA 发往控制环。
- **接入 MORLA 安全部署链路（分级上机铁律）**：
  - 策略节点持 MORLA `PolicyLease` 发布 `/right_hand/joint_commands`（12 关节名严格保序），由 `xhand_adapter` 执行硬限位、`command_timeout_s=0.5` 与急停撤防，驱动参数锁定 `ADR-009`（`kp=130, kd=120, 500 mA`）且 `update_rate:=50.0`；
  - Step 1 空手干跑（验证 0.4s Warmup、50Hz 抖动 `< 2ms`）$\rightarrow$ Step 2 视觉静态核对 $\rightarrow$ Step 3 低限流试跑 + 全量 JSONL 遥测与录像 $\rightarrow$ Step 4 全功能连续翻面验收与真机失败回溯迭代。
- **验收门禁**：真机连续成功完成 **≥ 5 次**任意随机目标姿态切换并稳定保持 1 秒，附完整视频 + JSONL 遥测分析报告（作为后续 Phase 2 遥操 RL 的严格对比基线！）。

---

### M7（Phase 2 第一站）：人类遥操轨迹一步到位采集 + AMP 风格先验与 Demo-RSI

- **目标**：在 M6 视觉追踪已就绪的基础上，复用本机 MORLA 已跑通的 **Quest 3 + `xhand_dex_retargeting_node`（`causal_geort` / `dexpilot`）** 遥操链路，**一步到位**采集包含手部 12-DOF 与物体 6-DOF 的 50 Hz 完整轨迹 `clip.npz`；先将其用于 **AMP 风格判别器 + Demo-RSI** 升级 Reorient（或 BlindSpinZ），与 Phase 1 纯 RL 基线做严格仿真 & 真机定量 A/B 对照。
- **核心产出与设计**（详细协议与公式见 §4.3）：
  1. **一步到位 50Hz 遥操采集器**（`scripts/teleop_record_clip.py`，部署至 `xhand-robot`）：
     - 必须在真机操作实物方块（禁止空手对着空气挥动，以物理接触天然杜绝自穿模），驱动锁 `ADR-009` 档位 + `update_rate:=50.0`；
     - 同步订阅 `/right_hand/joint_commands`、`/right_hand/driver/xhand_state`（`q_real`, `current_ma`, `calc_force`）以及 **M6 已就绪的 Gemini 335 物体位姿流**（同时支持 `--no-vision` 降级仅采手部），保存统一格式 `clip.npz`；
  2. **离线 MuJoCo 质检清洗工具**（`scripts/teleop_clean_and_audit.py`）：重采样至 `50.0 Hz`、静止段裁剪、M1/M2 `model.xml` 自碰撞体检（`< 2.0 mm`）、异常角速度剔除，并预计算 `dq_real` 与 `fingertip_pos_palm(T,15)`；
  3. **AMP 风格判别器 $D_\phi(s_t^{\text{amp}}, s_{t+1}^{\text{amp}})$ + Demo-RSI**：
     - 39D 纯手部状态 `[q_norm(12), dq_norm(12), fingertip_pos_palm(15)]` 的相邻帧转移（78D）训练 LSGAN + Gradient Penalty 判别器，输出风格奖励 $r_{\text{amp}}\in[0,1]$，总奖励 $r = r_{\text{task}} + w_{\text{amp}} r_{\text{amp}}$（扫参 $w_{\text{amp}} \in \{0.2, 0.5, 1.0\}$）；
     - 20–30% 回合从人类示范帧执行 Demo-RSI 初始化；
     - 在安全包络体检中把策略电流/Jerk 分布与真人遥操分布直接叠加对比。
- **验收门禁**：产出 ≥ 20 段质检通过的 `clip.npz`（`DEMO-01`，入档 §7.1B）；同种子同 DR 下完成 **Phase 1 纯 RL（M4/M6）vs Phase 2 +AMP（M7）** 的仿真与真机定量对照报告（达标数、掉落率、平均力矩/Jerk、步态自然度录像）。

---

### M8（Phase 2 第二站）：手物配对轨迹参考追踪 / Residual RL（对标 `wuji-mjlab/pen_spin`）

- **目标**：利用 M7 产出的完整手物配对 `clip.npz`（或按同一管线新录其他物体的示范轨迹），复刻 `wuji-mjlab/tasks/pen_spin` 的 **Reference Tracking + Residual RL** 范式，把本项目从“单一转方块仓库”升级为 **XHand 通用灵巧技能学习平台**。
- **适用任务**（按兴趣任选 1–2 个落地）：
  - **Cube 花式连续动作**（如快速多面连翻 / 指尖抛接 / 指定轴速花式转）；
  - **转笔（Pen Spin）**：长杆物体 6-DOF 跟踪 + 拇指/食指/中指接力旋转（最贴近 `wuji-mjlab/pen_spin`）；
  - **拧螺丝 / 拧瓶盖（DexScrew 类任务）**：人手遥操示范一次旋拧周期，RL 学会抗摩擦/偏心扰动的连续无限旋拧。
- **核心机制**（详细公式见 §4.3）：`TrajectoryGroup` + 自适应阶段桶采样（`AdaptiveSampling`）+ 手物联合 RSI + 残差动作 $q_{\text{target}}(t) = \operatorname{clip}\!\big(q_{\text{ref}}(t) + s_{\text{res}} \cdot a_t\big)$ + 物体/手指多维度追踪奖励与早停。
- **验收门禁**：至少 1 项人类示范技能在仿真全量 DR 下成功率 ≥ 85%，并完成 **“纯开环回放人类轨迹（Open-loop Replay）vs Residual RL 闭环”** 真机对比测试。

---

### M9（进阶创新）：超越 `wuji-mjlab` —— XHand 5×3 指尖触觉 + 人类先验抗遮挡融合

- **动机**：`wuji-mjlab` 的 WUJI Hand 2 没有标配 5 指 3D 触觉，极度依赖外部相机；而 XHand 1 **自带 5×120 三轴触觉且 MORLA 已打通实机 `calc_force` 与 MuJoCo 触觉标定**。叠加 M7 的人类步态先验后，将形成独具辨识度的研究级成果。
- **推荐路线**：
  1. **低维触觉合力增强**：在 Policy Obs 中追加 5 个指尖的 3D 接触合力（**15 维**，与真机 `XHandStateArray.sensor_states[].calc_force` 统一坐标系并加 `0.1 N` 量化噪声与零漂 DR）；
  2. **重度视觉遮挡课程**：训练中将视觉丢帧/黑屏窗口从单帧 2% 提升至 `0.5–1.5 s` 连续遮挡，倒逼 GRU 策略学会“视觉正常时靠视觉精准对准，手指挡住相机时靠 5×3 触觉 + 人类步态先验继续稳住不掉落”；
  3. **论文级四场景消融**：在“正常光照 / 部分遮挡 / 1 秒完全黑屏 / 未知表面摩擦方块”四场景下，定量对比 **纯视觉 RL（M6）vs 纯视觉+AMP（M7）vs 触觉+AMP（M9）** 的真机成功率与防掉落率。

---

## 4. 关键任务 MDP 规格与人类遥操统一数据协议（V2.1）

> **迭代规范**：本节按执行顺序冻结 **M3 纯 RL 盲转规格（§4.1）**、**M4 纯 RL 全 $SO(3)$ Reorient 规格（§4.2）** 以及 **Phase 2（M7–M8）统一遥操数据协议与 AMP / Residual Tracking 接口（§4.3）**；后续凡调整权重、维度或 DR 边界，须同步更新本节并在 §6/§7 留痕。

### 4.1 Phase 1 任务 v0（M3：`XHandRight-BlindSpinZ-50Hz`）冻结 MDP 规格（V2.2 实测校准版）

#### （1）仿真与控制时序（对齐 `ADR-004 / ADR-012`）
- 物理引擎：MuJoCo Warp（GPU 训练 **`timestep = 0.005 s` / 200 Hz，`implicitfast`，`iterations = 10, ls_iterations = 20, nconmax = 64, njmax = 256`**；全部碰撞体统一 `solref = (0.02, 1.5), priority = 1`，详见 `PIT-010`；CPU Sim2Sim 复验 `timestep = 0.002 s` / 500 Hz，`implicitfast`）
- 控制频率：**`decimation = 4`** $\Rightarrow$ 严格保持 **`step_dt = 0.02 s`（50 Hz）**，对齐 `ADR-004`
- 并行与回合：`num_envs = 4096`，`episode_length_s = 20.0`（1000 步），GPU 2 实测稳定吞吐 `75k–84k` 50Hz RL steps/s
- 方块标称规格：**`58 mm` 边长、`60 g` 质量**（`ADR-007`）；初态采用五指等距指尖杯 `cup_2`（`REORIENT_DEFAULT_JOINT_POS`）并在掌心系 `(0.100, 0.005, 0.115)` 处生成（世界系 `(0.115, -0.005, 0.350)`，`t0Pen = 0.00 mm`，五指距方块中心 `53–57 mm`，静止 `off_sq = 0.0006`，详见 `PIT-011`）

#### （2）Observation 规格（Actor 36D GRU / Critic 103D Privileged）

| 组 | Term 名 | 维度 | 公式 / 物理含义 | 训练加噪 / DR 注入 |
| :--- | :--- | :-: | :--- | :--- |
| **Policy** | `noisy_joint_angles` | **12** | 软限位归一化关节角 $\in [-1, 1]$（严格按 §2.1 顺序 `0..11`） | `U(-0.04, 0.04)` + `encoder_bias ±0.02 rad`（覆盖 M2 `J00` `-18 mrad` 偏置） |
| **Policy** | `qpos_error` | **12** | $\operatorname{norm}(q) - \operatorname{norm}(q_{\text{target}})$（隐式接触力/堵转代理信号） | 跟随观测噪声 |
| **Policy** | `action_history` | **12** | 上一拍原始策略输出 `prev_action` $\in [-1, 1]$ | 无 |
| **Policy 合计** | — | **36** | 接 **1 层 GRU(256)**（`history_length = 1`，由 GRU 隐状态整合滑移与相位） | `enable_corruption = True` |
| **Critic** | `clean_actor_obs` | **36** | 上述 3 项无噪真值 | 无 |
| **Critic** | `true_joint_pos` / `vel` | **24** | 真实关节角（12）+ 真实关节角速度（12） | 无 |
| **Critic** | `fingertip_pos_palm` | **15** | 5 个指尖 site 在掌心坐标系下相对坐标 | 无 |
| **Critic** | `cube_state_palm` | **15** | 掌心系下方块位置（3）+ 6D 朝向（6）+ 线速度（3）+ 角速度（3） | 无 |
| **Critic** | `env_aux_dr` | **13** | 出笼计数器（1）+ 当前环境关键 DR 参数归一化值（6）+ 手掌 6D 姿态（6） | 无 |
| **Critic 合计** | — | **103** | 3 层 MLP `[512, 256, 128]`（ELU） | `enable_corruption = False` |

#### （3）Action、EMA 平滑与 M2 延迟队列规格（12 维）
- 类型：`JointPositionOffsetEMADelayAction`（`src/xhand_reorient/tasks/common/actions.py`）
- 变换链路：
  1. `clamped = clamp(a_t, -1.0, 1.0)`
  2. `raw_target = clamp(q_default + 0.75 * clamped, soft_low, effective_high)`（针对 12-DOF 每指仅 2 个屈伸关节将 `action_scale` 调为 `0.75` 以覆盖全行程，同时 `J03 index_bend_joint` 上界保守锁死 `+0.20 rad` 规避 `PIT-009`）
  3. `q_ema = 0.3 * raw_target + 0.7 * q_ema_prev`（`ema_alpha = 0.3`）
  4. **Warmup**：回合前 `0.4 s`（20 步）强制输出 `q_default`（`cup_2` 托举稳态）
  5. **传输延迟（对齐 `ADR-009`）**：默认延迟 **`1` 拍（`20 ms` @ 50Hz）**，训练期 DR 随机采 `{1, 2}` 拍（`20 / 40 ms`），`apply_actions()` 写入执行器前扣减 `encoder_bias`

#### （4）Reward、Termination 与 Recurrent PPO 配置（M3 50Hz，`EXP-001 v3` 实测锁定）

| 类别 | Term 名 | 实测锁定权重 | 公式 / 逻辑 | 设计意图与实测校准依据 |
| :--- | :--- | :-: | :--- | :--- |
| **主任务** | `angvel_z` | **`+25.0`** | $\operatorname{clip}(\omega_{+x,\text{palm}},\; -2.0,\; +2.5)$（掌局部 `+X` = 世界 `+Z`） | 最高 `+62.5/s`（转满 1 圈收益 `+157` 显著压过掉块风险 `-52`），驱动确定性多指循环换指步态；上限 `+2.5 rad/s` 防猛甩作弊 |
| **稳态约束** | `off_axis_angvel` | **`-0.3`** | $-(\omega_{y,\text{palm}}^2 + \omega_{z,\text{palm}}^2)$ | 抑制绕 X/Y 翻滚；经 `PIT-010` 修正后静止噪声由 `2.05` 降至 `0.0006`，实测蓝面全程水平朝上 |
| **稳态约束** | `cube_linvel` | **`-4.0`** | $-\|v_{\text{cube,palm}}\|_2^2$ | 抑制方块颠簸与滑窜 |
| **辅助姿态** | `palm_detach` | **`+1.0`** | 掌心无接触且远端指节接触方块时给 `1.0`（`EXP-005` 消融对照） | 鼓励指腹离掌承托驱动 |
| **防掉落** | `cage_escape` | **`-50.0`** | 动态掌心 AABB 越界计数递增惩罚（`drop_scale=4.0, max_outside_steps=25` / 0.5s） | 完整掉落总罚约 `-52`：足以严防掉落，同时避免 `-520` 悬崖吓阻策略松指换位（`PIT-012`） |
| **真机友好** | `torque` | **`-0.3`** | $-\sum_{i=0}^{11} (\tau_i / \tau_{\max,i})^2$（按 M2 `forcerange` 归一化） | 针对 XHand `kp≈9 N·m/rad` 高刚度预紧校准（防止过重惩罚扼杀正常捏持），实测饱和率 `< 1.8%` |
| **真机友好** | `action_hf` | **`-5.0`** | $-\|\Delta^2 q_{\text{ema}}\|_2^2$（平滑指令二阶差分 Jerk 惩罚） | 兼顾早期探索与平滑控制（实测 Jerk RMS `0.016 rad`，`EXP-003` 置 `0.0` 消融对照） |
| **防卡死** | `finger_collision` | **`-0.5`** | 手指胶囊自碰撞对计数惩罚 | 抑制指间硬挤死锁 |
| **姿态正则** | `hand_pose` | **`-0.05`** | $-\|q - q_{\text{default}}\|_2^2$ | 温和拉回 `cup_2` 工作区 |
| **可选消融** | `tip_slide` | **`0.0`** | M3 起步置 `0.0` | 12-DOF 缺少中/无名/小指侧摆，允许指腹适度滑动辅助回位 |

- **Termination**：`time_out`（20s）+ `cage_drop`（出笼累计 25 步）+ `nan_guard`（任意位置/速度 NaN 立即重置并记警报）。
- **Recurrent PPO（`blind_spin/rl_cfg.py`）**：Actor = `GRU(256) + MLP(512,256,128)`，`HeteroscedasticGaussianDistribution(init_std=0.45, std_range=(0.10, 0.80))`（`std <= 0.80` 封顶防止噪声抖动作弊，`PIT-012`）；Critic = `MLP(512,256,128)`；`gamma=0.995`、`lam=0.95`、`num_steps_per_env=48`（`0.96 s` BPTT 覆盖完整换指周期）、`lr=3e-4 (adaptive, desired_kl=0.01)`、`entropy_coef=0.0005`、`max_iterations=1000`（`196.6M` 步）。

#### （5）基于 M2 实测校准的 Domain Randomization（M3 基线）
- **Startup DR（14 项，以 M2 `SYSID-003` 为中心值）**：
  - 执行器与摩擦：`kp ∈ [0.75, 1.35]×`、`kv ∈ [0.5, 1.8]×`（log-uniform）、`armature ∈ [0.75, 1.3]×`、**`frictionloss ∈ [0.5, 1.8]×`**（显式覆盖 `J03` 静摩擦波动）、`forcerange ∈ [0.8, 1.1]×`；
  - 编码器与延迟：**`encoder_bias ∈ [-0.02, +0.02] rad`**（覆盖 `J00` `-18 mrad` 下垂）、控制延迟 `delay ∈ {1, 2}` 拍；
  - 方块与接触：尺寸 `[0.90, 1.10]×`（基于 `58 mm` 覆盖 `52–64 mm`）、质量 `[0.5, 1.5]×`（`30–90 g`）、质心偏移 `±3 mm`、表面摩擦 `[0.55, 1.45]×`、指尖硅胶/硬壳分区 `solref`/`solimp` 与胶囊半径 `[0.97, 1.03]×`、连杆质量/惯量 `[0.6, 1.4]×`。
- **Reset DR**：手掌桌面支架倾角 Pitch `[-0.15, +0.10] rad`（绕掌心枢轴旋转）、方块在倾斜掌心系下随机 Z 朝向 + `±8 mm` 位置抖动（保证 `t0Pen = 0.00 mm`）、关节微随机扰动。
- **Interval DR（移至 M4）**：实测证明盲转期施加 `0.10 m/s` 随机速度踢击会迫使无视觉策略退化为静态死抓（`PIT-012`），故将 `object_disturbance_force` 留待 M4 视觉闭环任务启用。

#### （6）M3 配套学习项：手写 ~200 行精简 PyTorch PPO 清单
- 目标文件：`scripts/mini_ppo_practice.py`（独立脚本，仅依赖 `torch` + `numpy` + 简单连续控制环境）
- 必须亲手实现并逐项验证的 **5 个模块 & 5 个经典陷阱**：
  1. `RunningMeanStd`：在线归一化观测，验证**必须冻结均值/方差后再推理**；
  2. `ActorCritic`：连续动作高斯策略（共享或分离状态无关 `log_std`），验证 `Normal.log_prob(a).sum(dim=-1)` 必须按动作维求和；
  3. `compute_gae`：GAE($\gamma, \lambda$)，验证**区分真死亡（`terminated` 乘 0）与时间截断（`truncated` 用 $V(s_{t+1})$ bootstrap）**；
  4. `ppo_update`：多 epoch mini-batch 更新 + `advantage` 批内标准化 + `ratio = exp(logp - old_logp)` 双侧 clip + 梯度范数裁剪 `max_norm=1.0`；
  5. 诊断仪表盘：实时打印 `approx_kl`、`clip_frac`、`explained_variance`、`std` 衰减趋势，建立看懂 `rsl-rl` TensorBoard 曲线的直觉。

---

### 4.2 Phase 1 任务 v1（M4：`XHandRight-Reorient-50Hz` 纯 RL 全 $SO(3)$）目标 MDP 规格

> 以下参数由 `wuji-mjlab` 50Hz 基准按 XHand 12-DOF 映射推导，并已融合 M2 System ID 实测参数（`ADR-009` / `PIT-009`），作为 M4 纯 RL 训练基线（M7 时可无缝叠加 `amp_style` 做严格 A/B）。

#### （1）仿真与控制时序
- `timestep = 0.01 s`（100 Hz，Euler，`iterations = 8`；M5 Sim2Sim 用 `0.002 s, implicitfast` 复验）
- `decimation = 2` $\Rightarrow$ 策略控制周期 `step_dt = 0.02 s`（**50 Hz**）
- `num_envs = 4096` 或 `8192`，`episode_length_s = 50.0`（2500 步）

#### （2）Observation 规格（Actor 45 维 / GRU 256）

| 组 | Term 名 | 维度 | 公式 / 定义 | 训练加噪 / 故障注入 |
| :--- | :--- | :-: | :--- | :--- |
| **Policy** | `noisy_joint_angles` | **12** | 软限位归一化关节角 $\in [-1, 1]$ | `U(-0.06, 0.06)` + `encoder_bias ±0.02 rad` |
| **Policy** | `qpos_error` | **12** | $\operatorname{norm}(q) - \operatorname{norm}(q_{\text{target}})$ | 跟随观测噪声 |
| **Policy** | `cube_pos_in_tag` | **3** | 方块中心在 `right_wrist_tag` 系下坐标 | `U(-0.008, 0.008)` m + 2% 离群值注入 |
| **Policy** | `cube_ori_error` | **6** | Tag 系下 $q_{\text{cube}} \otimes q_{\text{goal}}^{-1}$ 的 6D 旋转表示 | `N(0, 0.05)` + 2% 随机 $SO(3)$ 注入 |
| **Policy** | `action_history` | **12** | 上一帧原始动作 `prev_action` | 无 |
| **Policy 合计** | — | **45** | `history_length = 1`（由 1 层 GRU 256 承接时序） | `enable_corruption = True` |
| **Critic** | 特权组 | **~293** | 上述无噪版(45×3) + `true_joint_pos`(12×3) + `true_joint_vel`(12×3) + `fingertip_pos`(15×3) + `cube_clean`(9) + `cube_vel`(6) + `pert`(9) + `state_progress`(4) + `cage_counter`(1) + `dr_params`(6) + `palm_rot_6d`(6) | `enable_corruption = False` |

*(注：M9 触觉版在 Policy 中追加 `fingertip_tactile_force` 15 维，并加 `0.1 N` 量化噪声与长窗视觉黑屏 DR。)*

#### （3）Action 与延迟规格（12 维）
- 类型：`JointPositionOffsetEMAAction` + M2 延迟队列（默认 `1` 拍 / `20 ms`，DR `{1, 2}` 拍）
- 变换：`clamped = clamp(a, -1, 1)` $\rightarrow$ `raw = clamp(q_default + 0.5 * clamped, soft_low, soft_high)` $\rightarrow$ `q_target = 0.3 * raw + 0.7 * q_prev`
- Warmup：前 `0.4 s`（20 步）强制输出 `q_default`（Cage 托举姿态）

#### （4）Reward & Termination 初始配置（50Hz）
- **正向任务项**：
  - `orientation_alignment`（`+15.0`）：线性分段容忍（`bound=0.2 rad, margin=π`）
  - `hold_escalation`（`+4.694`）：达标（连续 13 步 $< 0.2\text{ rad}$）后 50 步保持窗口内递增奖励
  - `palm_detach`（依 M3 消融结论取值，默认 `+0.2`）
  - *(Phase 2 / M7 扩展钩子)*：`amp_style`（$+w_{\text{amp}}\,r_{\text{amp}}$，M4 阶段关闭为 `0.0`，M7 阶段开启做纯 RL vs +AMP 严格对照）
- **约束与安全正则项**：
  - `cage_escape`（`-500.0`）：动态掌心 AABB 越界计数递增惩罚（`max_outside_steps=25` / 0.5s）
  - `torque`（`-24.0`）：按 M2 拟合力矩上限归一化力矩平方和
  - `action_hf`（`-30.0`）：平滑后指令的二阶差分（Jerk）平方和
  - `tip_slide`（`-0.3`，可按 12-DOF 表现调优）：指尖接触时的相对滑移速度惩罚
  - `finger_collision`（`-1.0`）：手指自碰撞惩罚
  - `hand_pose`（`-0.2`）：相对 `q_default` 偏离平方和
- **Termination**：`time_out`（50s）+ `cage_drop`（出笼累计 25 步）+ `nan_guard`

#### （5）Domain Randomization 初始配置（基于 M2 `SYSID-003` 实测中心值）
- **Startup DR**：
  - 方块：以 `58 mm / 60 g` 为中心，尺寸 `0.88~1.12x`（训稳后可放宽至 `0.85~1.15x`）、质量/惯量 `0.4~1.6x`、质心 `±3 mm`；
  - 手部驱动（M2 中心值）：`kp 0.75~1.35x`、`kv 0.5~1.8x`（log-uniform）、`armature 0.75~1.3x`、**`frictionloss 0.5~1.8x`**、**`encoder_bias ±0.02 rad`**、`delay ∈ {1, 2}` 拍、连杆质量惯量 `0.5~1.5x`；
  - 接触与软垫：摩擦 `0.55~1.45x`、胶囊尺寸 `0.97~1.03x`、**指尖触觉硅胶区 `solimp` 柔顺参数随机化** + 表面位置 `±0.5 mm` 抖动。
- **Reset DR**：手掌 Pitch `[-0.35, 0.1] rad`、初始关节微张、方块 $SO(3)$ 随机旋转 + `±1 cm` 偏移。
- **Interval DR + 课程**：回合 3 秒后每隔 `0.6~1.8 s` 施加 `[0.05, 0.15] m/s` 随机速度冲击，受 `linear_progress × adaptive_episode_curriculum(target_steps=2000)` 动态调制。

---

### 4.3 Phase 2（M7 / M8）人类遥操轨迹统一数据协议（`clip.npz`）与 AMP / Residual Tracking 接口

> **统一协议原则（ADR-011）**：因 Phase 2 在 M6 视觉闭环之后启动，默认采集即可**一步到位**记录完整手物配对字段（同时保留 `--no-vision` 纯手部兼容开关）；时间基准严格锁定 **50.0 Hz（`dt = 0.02 s`）**，12 关节顺序严格锁定 §2.1 `0..11`，向后兼容 `wuji-mjlab/tasks/pen_spin` 的 `TrajectoryGroup` 加载方式。

#### （1）统一 `clip.npz` 字段契约

| 字段名 | 形状 / 类型 | 必选 / 可选 | 物理定义与坐标系 |
| :--- | :--- | :-: | :--- |
| `fps` | scalar `float32` | **必选** | 固定 `50.0`（与控制周期 `dt = 0.02 s` 严格一致） |
| `joint_names` | `(12,)` `str` | **必选** | 显式写入 §2.1 12 关节标准名（加载时强校验顺序） |
| `q_real` | `(T, 12)` `float32` | **必选** | 真机实测关节角（rad，来自 `/right_hand/driver/xhand_state`） |
| `q_cmd` | `(T, 12)` `float32` | **必选** | 遥操下发目标角（rad，来自 `/right_hand/joint_commands`） |
| `dq_real` | `(T, 12)` `float32` | **必选** | 经零相位 Savitzky-Golay 滤波后的一阶有限差分角速度（rad/s） |
| `current_ma` | `(T, 12)` `float32` | **必选** | 实测电机电流（mA），用于安全包络对比 |
| `calc_force` | `(T, 5, 3)` `float32` | **必选** | 5 指尖三轴触觉合力（N），供接触相位分析与 M9 先验 |
| `fingertip_pos_palm` | `(T, 15)` `float32` | **清洗生成** | 离线用 M1 `model.xml` FK 计算的 5 指尖在掌心系下的 3D 坐标（m） |
| `has_object_pose` | scalar `bool` | **必选** | `True` 表示含配对物体 6-DOF（M7 默认）；`False` 表示仅手部数据 |
| `obj_pos_tag` | `(T, 3)` `float32` | **配对必选** | 物体中心在 `right_wrist_tag` 系下位置（m，来自 M6 Gemini 335 视觉流） |
| `obj_quat_tag` | `(T, 4)` `float32` | **配对必选** | 物体在 `right_wrist_tag` 系下单位四元数 `(w, x, y, z)`（符号连续化） |
| `obj_valid` | `(T,)` `bool` | **配对必选** | 该帧视觉 PnP 是否有效（清洗时短丢帧插值，长丢帧切段剔除） |
| `meta_json` | scalar `str` | **必选** | JSON 字符串：录制日期、操作者、任务标签（`spin_cw` / `reorient` / `pen_spin`）、物体规格、固件档位（`kp/kd/ma`）、清洗穿透统计 |

#### （2）离线 MuJoCo 清洗质检门禁（`teleop_clean_and_audit.py`）
每条原始录数须通过以下自动检查才允许进入 `data/teleop_clean/`：
1. **时间戳重采样**：线性/SLERP 重采样至严格 `50.0 Hz`，丢包间隔 `> 60 ms` 自动在此处切段；
2. **静止段裁剪**：剔除首尾及中途连续 `> 0.5 s` 全手最大角速度 `< 0.05 rad/s` 的发呆片段；
3. **MuJoCo 自碰撞体检**：逐帧写入 M1/M2 `model.xml` 运行 `mj_forward`，丢弃或截断手指间穿透 `> 2.0 mm` 的异常帧；
4. **运动学平滑过滤**：角速度峰值 `> 6.0 rad/s` 的跳变帧判为传感器毛刺并剔除；计算 `dq_real` 与 `fingertip_pos_palm(T, 15)` 缓存进 `.npz` 加速训练加载。

#### （3）方法一：AMP 风格判别器 + Demo-RSI 接口（M7）
- **AMP 状态表征**（纯本体，39 维）：
  $$s_t^{\text{amp}} = \big[\operatorname{norm}(q_t)\in\mathbb{R}^{12},\; \operatorname{clip}(\dot{q}_t / 5.0, -1, 1)\in\mathbb{R}^{12},\; p_{\text{tips\_palm}}(t)\in\mathbb{R}^{15}\big] \in \mathbb{R}^{39}$$
- **判别器网络 $D_\phi(s_t^{\text{amp}}, s_{t+1}^{\text{amp}})$**：输入相邻两帧拼接（78 维），2 层 MLP `[256, 256]`（ELU + LayerNorm），输出实数打分；
- **LSGAN + Gradient Penalty 训练目标**（每个 PPO iteration 同步更新 1–2 步，replay buffer 缓存历史策略转移防模式震荡）：
  $$\mathcal{L}_D = \frac{1}{2}\mathbb{E}_{(s,s')\sim\mathcal{D}_{\text{human}}}\!\big[(D_\phi(s,s') - 1)^2\big] + \frac{1}{2}\mathbb{E}_{(s,s')\sim\pi}\!\big[(D_\phi(s,s') + 1)^2\big] + \lambda_{\text{gp}}\,\mathbb{E}_{\mathcal{D}_{\text{human}}}\!\big[\|\nabla_{(s,s')} D_\phi(s,s')\|_2^2\big]$$
- **风格奖励与总奖励合成**：
  $$r_{\text{amp}}(s_t, s_{t+1}) = \max\!\Big(0,\; 1 - 0.25\big(D_\phi(s_t, s_{t+1}) - 1\big)^2\Big) \in [0, 1], \qquad r_t^{\text{total}} = r_t^{\text{task}} + w_{\text{amp}}\,r_{\text{amp}}$$
- **Demo-RSI 初始化**：回合重置时以概率 $p_{\text{rsi}} \in [0.2, 0.3]$ 从 `DEMO-01` 随机采样人类帧作为初始状态（若含 `obj_pos_tag/obj_quat_tag` 则手物联合初始化，并校验 `t0Pen < 0.2 mm`）。

#### （4）方法二：手物配对轨迹参考追踪 / Residual RL 接口（M8，对标 `wuji-mjlab/pen_spin`）
- **多轨迹加载与自适应采样**：复用 `wuji-mjlab/tasks/pen_spin` 的 `TrajectoryGroup` 与 `AdaptiveSampling`（把单条示范按相位切成 $K$ 个时间桶，按失败率动态加权采样起始相位）；
- **手物联合 RSI**：重置时直接将手指 $(q, \dot{q})$ 与物体 $(p_{\text{obj}}, q_{\text{obj}}, v, \omega)$ 设为参考轨迹相位 $t_0$ 的配对状态（叠加微小随机扰动）；
- **残差动作空间（Residual Policy）**：
  $$q_{\text{target}}(t) = \operatorname{clip}\!\Big(\text{EMA}\big(q_{\text{ref}}(t) + s_{\text{res}} \cdot \operatorname{clip}(a_t, -1, 1)\big),\; q_{\text{soft\_low}},\; q_{\text{soft\_high}}\Big)$$
  再经 M2 实测 `20 ms` 延迟队列下发；Actor 观测中附加当前相位编码 $(\sin 2\pi\phi, \cos 2\pi\phi)$ 与未来短窗参考偏差 $q_{\text{ref}}(t+\Delta t) - q_t$；
- **追踪奖励结构**：指数核物体位置/姿态误差奖励 + 手指关节/指尖位置追踪奖励 + 接触保持奖励 + 残差幅值/Jerk 正则，提前偏离参考轨迹超过阈值时触发早停（Early Termination）提高采样效率。

---

## 5. 硬件拓扑、环境基线与视觉/方块制作方案（已冻结 V1.0）

### 5.1 三端机器与硬件基线（2026-12-22 确认）

> **安全规范**：本文档仅记录 SSH 别名（具体主机 IP/端口请维护在本地 `~/.ssh/config`），**严禁将公网 IP、明文密码或私钥写入仓库或文档**；建议各机间统一使用 `ssh-copy-id` 公钥免密登录。

| 编号 | 确认项 | 已确认配置 | 关键工程注意与待实测项 |
| :-: | :--- | :--- | :--- |
| **Q1** | **GPU 训练机** | `ssh haining14`（主机/端口配置在本地 `~/.ssh/config`，GPU 训练机，Ubuntu 22.04.5，64 核 CPU，251 GB RAM，`/` 剩余 110 GB） | **✅ M0 已实测**：4×RTX 3090 24GB，Driver `580.196.11` / CUDA `13.0`。GPU 0/1/3 有 vLLM 占用，**GPU 2 空闲（24,110 MiB）**，训练固定使用 `CUDA_VISIBLE_DEVICES=2`。已在 `~/xhand-reorient-mjlab/.venv` 建好隔离 `uv` 环境（`mjlab` + `mujoco_warp 3.11.0` + `torch 2.7.1+cu128` + `rsl-rl-lib 5.4.2` + `onnxruntime 1.32.0`），不污染已有 conda 环境。 |
| **Q2** | **Robot 主机与 XHand 通信** | `ssh xhand-robot`（局域网真机控制机，配置在本地 `~/.ssh/config`，Ryzen 7 5800H 16 核，14 GB RAM，Ubuntu 22.04.5 + ROS 2 Humble）；FTDI USB-RS485-WE（`/dev/ttyUSB0 @ 3,000,000 baud`，`latency_timer = 1 ms`）；右手 `SN=012R320220260204030`，`SDK 1.4.2` / `palm_fw 1.4.3` | **✅ M0 已实测**：`send_command + read_state(False)` 单周期 **`10.20 ms`（`p95=10.79 ms`，`98.0 Hz`）**，50 Hz 节拍下 `0/150` 超时、零误码，**正式锁定 50 Hz 控制频率**！注意：严禁在 50 Hz 环路里再调 `read_state(True)`（耗时翻倍至 `20.36 ms`），且启动 MORLA `xhand_control_ros2` 必须显式指定 `update_rate:=50.0` 以上（源码默认仅 `10.0 Hz`）。 |
| **Q3** | **安装方式** | **桌面独立 3D 打印支架**固定 XHand 右手 | 极好（无机械臂柔性与耦合误差）；需在支架上预留平整刚性平面（`≥ 60×60 mm`）粘贴手腕基准 AprilTag，并从支架 CAD 导出 Tag 相对 `right_hand_link` 的精确 `(xyz, quat)` |
| **Q4** | **相机与视觉方案** | **Orbbec Gemini 335**（目前尚无方块与标识，从零制作） | RGB 为**卷帘快门**（1080p@30fps，低分辨率可达 60fps），双目 IR 为**全局快门**（关激光散斑后可得高帧率无果冻灰度图）。具体选型与制作流程见 §5.2 |
| **Q5** | **代码仓库布局** | 独立新建目录：`~/Desktop/xhand-reorient-mjlab/`（同步至 GPU 机） | 与 `Desktop/MORLA`（ROS 2 Humble 系统 Python）彻底隔离；训练产出的 `policy.onnx` + `deploy_constants.yaml` 通过轻量部署节点接入 `MORLA` 的 `xhand_adapter` |

---

### 5.2 方块、AprilTag/ArUco 标识与 Gemini 335 视觉追踪完整方案（从零落地指南）

参考 `wuji-mjlab` 实机验证成熟的**双标签体系**（见 `wuji-mjlab/deploy/reorient/scripts/cube_world_observer.py` 与 `cube_tags.json`），结合 Gemini 335 与 XHand 12-DOF 特点，完整做法分 **4 步**：

#### 第 1 步：双标签体系设计（为什么用两套码 + 每面 4 枚小码？）
1. **支架基准码（1 枚）—— AprilTag `tag36h11`（ID = 0）**
   - 有效尺寸（**黑框外沿**，不含外侧留白）：`50.0 mm`（或 `50.4 mm`，实测游标卡尺核准后写入配置，1 mm 误差会等比缩放全空间坐标！）。
   - **作用**：固定贴在 3D 打印支架预设平面上。每次启动视觉节点时，连续采集静止 100 帧求平均，锁定“相机 $\rightarrow$ 支架 Tag”的刚体变换 `T_cam_tag`；锁定后即使转方块时手指挡住支架 Tag，世界坐标系依然完全不受影响。
2. **方块追踪码（6 面 × 4 枚 = 24 枚）—— OpenCV ArUco `DICT_4X4_50`（ID = 0 ~ 23）**
   - **为什么不用每面 1 枚大码？** 掌内转方块时手指必然压在方块表面，单枚大码只要被指尖遮住一角就会彻底丢帧；
   - **每面贴 4 枚小 ArUco（呈上/下/左/右十字对称排布）**：
     - 即使 1–2 根手指压住半个面，剩余小码仍可识别；
     - 用 OpenCV `aruco.Board` 把同时可见的多个面、多个小码角点**联合求解单个 PnP**，彻底消除单 Tag 平面翻转歧义（IPPE ambiguity），抗遮挡和姿态精度远高于单码；
     - 6 面分别使用互不重复的 4 个 ID（TOP: 0–3, RIGHT: 4–7, BOTTOM: 8–11, LEFT: 12–15, BACK: 16–19, FRONT: 20–23），一眼确定唯一 3D 朝向。
   - **推荐几何尺寸**（待 M1 仿真确认方块边长后锁定）：
     - 若方块边长 `cube_size = 56 mm`（或 `58 mm`）：单枚小码边长 `tag_size = 13.5 mm`（黑框外沿），4 枚小码中心距面中心偏移 `tag_center_offset = 18.5 mm`（保证每枚小码外侧留足 ≥ 2 mm 白色静区 Quiet Zone，且不压到 3–4 mm 棱边倒角上）。

#### 第 2 步：实物方块与贴纸的零门槛制作流程
1. **3D 打印方块**：
   - 先等 **M1** 在 MuJoCo 里测完 54 / 56 / 58 / 60 mm 哪一档最适合 XHand 12-DOF 掌内包络，再定死尺寸；
   - 材料用 **哑光白/浅灰 PLA 或 PETG**，外壳壁厚 `1.6–2.0 mm` 中空打印（内部可留配重槽或填充，目标总重 **50–70 g**），12 条棱边做 `3–4 mm` 圆角倒角防卡指缝；
   - 表面贴纸后如太滑，可在贴纸间隙或方块棱边贴极薄透明磨砂防滑点/控制表面摩擦，与 M4 的摩擦 DR 区间匹配。
2. **贴纸生成与粘贴（M6 前编写一键脚本）**：
   - 用 Python（OpenCV + ReportLab）一键生成 **1:1 原始毫米尺寸 A4 PDF**（打印时务必选 `100% 实际大小 / 无缩放`，严禁选“适应页面”！）；
   - 打印介质选 **哑光铜版不干胶贴纸（不要覆亮膜，反光会直接导致角点检测失效！）**；
   - 印好后先用游标卡尺量一下打印出来的 `tag_size` 和 `world_tag_size` 是否误差 `< 0.3 mm`，按六面定位框贴齐并写入 `cube_tags.json`。

#### 第 3 步：Orbbec Gemini 335 相机架设与最佳工作模式
- **架设位置**：桌面三脚架斜上方 `35–50 cm` 俯视整个手掌与支架 Tag（确保 Gemini 335 处于最佳清晰对焦区，且手掌朝上时能同时看到支架 Tag 和方块上方/侧方的 2–3 个面）。
- **光照与曝光（比算法更重要！）**：
  - 放一盏柔和漫反射桌面补光灯（避免硬直射高光打在贴纸上）；
  - 手动关闭自动曝光（Auto Exposure），把曝光时间压短（如 `2–5 ms`）换取极低运动模糊，对比度靠软件 CLAHE 补足。
- **双模式实测选型（M6 启动时 10 分钟测出最优）**：
  - **方案 A（首选测试）**：Gemini 335 **RGB 流（1280×720 @ 60fps 或 640×480 @ 60fps，YUYV/MJPEG）**，直接用 SDK 读取出厂内参 `K` 与畸变 `D`；
  - **方案 B（高速无果冻备选）**：若 RGB 卷帘快门在方块快速翻面时出现拖影，直接切用 Gemini 335 的 **左红外相机 IR 流（Global Shutter 全局快门，最高 60–90fps，通过 SDK 关闭 850nm 激光散斑投射器 `OB_PROP_LASER_BOOL=False`！）**——检测黑白 AprilTag/ArUco 只需要灰度图，IR 全局快门在强补光下天然零果冻效应！

#### 第 4 步：视觉追踪流水线与滤波（复刻并适配 `wuji-mjlab`）
```text
Gemini 335 (RGB 60fps 或 关散斑全局快门 IR 60~90fps)
  │
  ├─► [启动阶段] 检测支架 tag36h11 (ID=0) 静止 100 帧平均 -> 锁定 T_cam_tag
  │
  └─► [运行循环] CLAHE 局部对比度增强
        -> OpenCV ArUco (DICT_4X4_50, SUBPIX 亚像素角点精修) 检测可见小码
        -> aruco.Board 联合 solvePnP (重投影误差阈值 <= 6.0 px 剔除离群)
        -> 坐标变换至支架 Tag 系：T_tag_cube = inv(T_cam_tag) @ T_cam_cube
        -> SO(3) 切空间卡尔曼滤波 (旋转) + EMA 低通滤波 (位置)
        -> 通过 ZMQ / ROS2 发布 (cube_pos_tag[3], cube_quat_tag[4], timestamp, valid)
```
> **重要衔接**：在 **M3（纯 RL 单轴盲转）与 M4/M5（纯 RL 全 Reorient 仿真与 Sim2Sim）** 完成之前，不需要等贴纸和 Gemini 335 视觉标定——只要手边有一块 58 mm 左右实体方块（如标准三阶魔方或 3D 打印素模）即可立刻完成 M3 真机盲转闭环；等 M6 视觉打通验收纯 RL 后，这套 Gemini 335 视觉追踪还会直接复用到 M7–M8 的人类遥操轨迹采集中，一步到位记录完整手物配对数据！

---

## 6. 架构与关键决策日志（ADR）

| ID | 日期 | 决策内容 | 原因与依据 |
| :-: | :--- | :--- | :--- |
| **ADR-001** | 2026-12-22 | **资产源选择**：以 MORLA `xhand_nero_description.urdf` 右手子树 + 本地 STL 为唯一运动学与视觉真理源，独立脚本重构生成 `xhand_right_rl.xml`（胶囊碰撞 + 掌心凸包，去除 600 微球） | 实查发现 `xhand_right.urdf` 无几何体且动力学锁死；`xnero_dual.xml` 与真机 100% 同源但 600 微球+双臂不适合 GPU 并行；网传 URDF 存在坐标系与固件偏差风险 |
| **ADR-002** | 2026-12-22 | **框架选择**：主攻 `mjlab`（MuJoCo Warp）+ `rsl-rl`，独立仓库 `Desktop/xhand-reorient-mjlab/`；部署层复刻 `wuji-mjlab` 轻量 ONNX 推理并接入 MORLA `xhand_adapter` 安全护栏 | `mjlab` 轻量透明、易做 System ID 与 CPU Sim2Sim 复验，且与 ROS 2 系统 Python 环境完全隔离 |
| **ADR-003** | 2026-12-22 | **路线拆解**：在全 $SO(3)$ Reorient（M4）前增设无视觉单轴盲转（M3） | 隔离视觉误差，在方块/贴纸/相机未就绪前就能快速打通 XHand 12-DOF 资产 + System ID + 真机首次闭环 |
| **ADR-004** | 2026-12-22 | **控制频率正式锁定 `50 Hz`（`step_dt = 0.02s`，仿真 `timestep=0.01s, decimation=2`）**；RS485 部署闭环严格使用 `send_command() + read_state(id, False)` 单事务模式，严禁在 50 Hz 控制环中追加 `read_state(id, True)` | M0 真机实测确认：在 `FTDI latency_timer = 1 ms, 3 Mbps` 下，`send_command + read_state(False)` 耗时 `10.20 ms`（`p95 = 10.79 ms`，`98.0 Hz`），50 Hz 节拍 `0/150` 超时且每帧 `raw_position` 均实时刷新；而追加 `read_state(True)` 会导致 `20.36 ms` 与 `118/150` 超时。 |
| **ADR-005** | 2026-12-22 | **视觉标识采用双码抗遮挡方案 + Gemini 335**：支架贴 1 枚 `tag36h11 (ID=0)`、方块 6 面各贴 4 枚 `DICT_4X4_50 (ID=0..23)`，Gemini 335 优先实测 RGB 60fps 与关散斑全局快门 IR 60fps | 复刻 `wuji-mjlab` 已验证抗指尖遮挡方案；利用 Gemini 335 全局快门 IR 规避卷帘快门运动模糊风险 |
| **ADR-006** | 2026-12-22 | **XHand 右手胶囊碰撞覆盖方案**：四指近节采用掌背双 X 偏置胶囊（`r=8.0/7.6mm`），四指远节采用触觉软垫+背壳双胶囊，拇指宽 T30 指腹采用 3 胶囊平顶枕垫 + 2 背壳胶囊，手掌采用 `right_hand_link+back` 合并凸包（`maxhullvert=64`）；对固定基座掌心 `weldid=0` 显式配置 7 组近端指根 `<exclude>`（保留远端指尖↔掌心碰撞） | 四指 `link1` 截面呈长方形（厚 28mm × 宽 16.4mm，指间距 20mm），单胶囊会造成指间侵占或掌面误差；双胶囊在保持 ≥4mm 指缝同时把指尖工作面中位误差压到 `0.71mm`，且食指 `-5°` 触碰中指误差与真实 CAD 仅差 `0.28mm` |
| **ADR-007** | 2026-12-22 | **实物方块推荐印刷/打印规格锁定为边长 `58 mm`（56–58 mm 甜点区）、质量 `60 g`（55–65 g）、12 棱 `3–4 mm` 圆角倒角**；每面 4 枚 ArUco `DICT_4X4_50` 尺寸 `13.5 mm`、偏心 `18.5 mm` | M1 仿真 50–64 mm 梯度扫描表明：54mm 略显空旷，64mm 在默认 Cage 下开始触碰（`t0Pen=1.25mm`），56–58mm 兼具零初始穿模、饱满掌心包络与足够对角翻转余量（`58×√2=82mm < 85mm 掌宽`） |
| **ADR-008** | 2026-12-22 | **GPU 训练环境与并发策略**：在 `haining14` 上采用隔离 `uv` 环境 `~/xhand-reorient-mjlab/.venv`（国内使用清华 PyPI + NJU PyTorch cu128 源），固定绑定空闲卡 `CUDA_VISIBLE_DEVICES=2`（RTX 3090 24GB），训练优先采用 `num_envs = 4096` 或 `8192` | 避免与现有 `mujoco-rl` 等 conda 环境依赖冲突，避开 GPU 0/1/3 上的 vLLM 服务；实测 XHand M1 在 8192 并发下仅占 `569 MiB` 显存且吞吐达 `103,944` 50Hz RL steps/s |
| **ADR-009** | 2026-12-22 | **M3–M6 真机部署控制档位正式锁定为 `mode=3, kp=130, ki=0, kd=120, effort_limit_ma=500`，并在训练环境注入 `delay = 20 ms`（1 拍 @50Hz / 2 子步 @100Hz，DR 范围 `1–2` 拍）** | M2 三档真机实测对照证明：MORLA 默认 `80/0/400` 档位下全手唯一非拇指侧摆 `J03 index_bend_joint` 因静摩擦几乎堵死（稳态误差 `42.1 mrad`），`J00` 下垂 `37.4 mrad`；而 `130/120/500` 打通全部 12 自由度（近端上升 `62–65 ms`、超调 `2.3–4.9%`），留出验证 RMSE 降至 `10.56 mrad`（100Hz Euler `11.32 mrad`），且可直接通过 MORLA `xhand_adapter_right.yaml` 零改代码部署 |
| **ADR-010** | 2026-12-23 | **两阶段串行节奏 + 人类遥操 RL 双范式分工**：先集中完成 **Phase 1 纯 RL 全链路闭环（M0–M6：盲转 → 全 Reorient → Sim2Sim → 真机视觉验收）**，再进入 **Phase 2 人类遥操 RL（M7 AMP + Demo-RSI / M8 Residual Tracking RL）** | 先把纯 RL 仿真到真机跑通既能建立最干净、无污染的科学对比基线，又能避免在 M3–M6 阶段精力分散；且 M6 视觉打通后，M7 遥操采集天然一步到位产出完整手物配对 `clip.npz`，免去分两次录数 |
| **ADR-011** | 2026-12-23 | **统一 50Hz `clip.npz` 遥操数据契约与真机实物采集原则**：M7 复用 MORLA `Quest 3 + CausalGeoRT / DexPilot` + M6 Gemini 335 视觉流，强制真机抓实物操作（禁止空手虚抓），经 MuJoCo 离线自碰撞（`< 2.0 mm`）与限速清洗后统一入库 `clip.npz`（同时兼容 `--no-vision` 仅手部模式） | 真机抓实物由物理接触天然过滤空手重定向自穿模；同一份 `clip.npz` 既可直接喂给 M7 AMP（取 39D 手部状态），又可直接喂给 M8 `wuji-mjlab/pen_spin` 范式 `TrajectoryGroup`（取手物配对状态） |
| **ADR-012** | 2026-12-23 | **XHand 高刚度执行器训练步长与接触稳定性升级**：将 `mjlab` 物理子步升级为 **`200 Hz implicitfast (dt=0.005s, decimation=4)`** 保持严格 50 Hz 策略控制，统一手/块 `solref=(0.02, 1.5), priority=1`，锁定 `cup_2` 指尖杯初态与 `action_scale=0.75`，Recurrent PPO 采用 `GRU(256)+MLP(512,256,128), gamma=0.995, T=48, std<=0.80` | XHand M2 实测 `kp≈9.5, kv≈0.356` 为 WUJI Hand 2 的 7 倍，在 `100Hz Euler + solref=0.01` 下违背 Nyquist 稳定条件并诱发静止抖动与接触爆发（`PIT-010`）；升级 `200Hz implicitfast` 后静止 `off_sq` 降幅 >3000×，GPU 吞吐反升至 `80k steps/s`，且 `EXP-001 v3` 零退化跨至 CPU 500Hz Sim2Sim（`6.25 圈/20 s`） |

---

## 7. 实验、消融与测试记录表（持续追加）

> **记录规范**：每跑完一次重要实验（环境/资产验收、System ID、消融、训练里程碑、Sim2Sim、真机测试），必须新增一行并给出**实测数值**与**关键结论**。

### 7.0A M0 双端实测验收记录（2026-12-22 ✅ PASS）

#### （1）Robot 主机（`xhand-robot`）XHand 右手 RS485 真实通信压测（零力矩 `PASSIVE_MODE=0`，`3,000,000 baud`，`latency_timer=1 ms`）
- **设备实查**：`hand_id = 0`、`type = 'R'`、`SN = 012R320220260204030`、`SDK = 1.4.2`、`palm_fw = 1.4.3`、全部 12 关节故障码 `0`、压测全程最大关节位移 `0.000 rad`。

| 测试模式（每项 200 次，零力矩） | 误码数 | 持续频率 (Hz) | 平均耗时 (ms) | p50 (ms) | p95 (ms) | max (ms) | 50 Hz (20ms) 节拍结论 |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| A: 仅 `read_state(0, False)`（读 SDK 内存缓存） | 0 | 169,351 | 0.00 | 0.00 | 0.00 | 0.02 | 纯内存读，不发串口包 |
| B: 仅 `read_state(0, True)`（发串口主动轮询） | 0 | 98.2 | 10.18 | 10.65 | 10.74 | 10.92 | 单次 RS485 事务 ≈ 10.2 ms |
| **C: `send_command(mode=0) + read_state(False)`** | **0** | **98.0** | **10.20** | **10.65** | **10.79** | **10.86** | **✅ 150 拍 `0/150` 超时（IO 均 10.30 ms、max 10.97 ms），且 15/15 帧位置实时刷新！** |
| D: `send_command(mode=0) + read_state(True)` | 0 | 49.1 | 20.36 | 20.33 | 21.40 | 21.59 | ❌ 双串口事务导致 `118/150` 超时，**严禁在 50 Hz 环内使用** |

- **额外驱动代码审计**：`xhand_control_ros2.cpp` 第 179 行已正确调用 `read_state(id, false)`，但第 286 行默认 `update_rate = 10.0 Hz`——M2/M6 启动驱动时必须显式传 `update_rate:=50.0`（或 `80.0`）。
- **相机现况**：本次探查时 Gemini 335 尚未插在该机 USB 上，`pyorbbecsdk` 暂未安装（M6 视觉阶段接入即可，不阻塞 M2–M4）。

#### （2）GPU 训练机（`haining14`，别名 `haining14`）`mjlab` + 真实 XHand M1 GPU 并行压测
- **软件栈**（`~/xhand-reorient-mjlab/.venv`）：`Python 3.11.15`、`torch 2.7.1+cu128`、`mujoco 3.11.0`、`warp 1.20.1`（CUDA 13.4 / Driver 13.0）、`mujoco_warp 3.11.0`、`mjlab`（12 个内置任务就绪）、`rsl-rl-lib 5.4.2`、`onnxruntime 1.32.0`。
- **实测 GPU 2（RTX 3090 24 GB，`CUDA_VISIBLE_DEVICES=2`）吞吐**：

| 压测场景 | 并行环境数 (`nworld`) | 物理步速 (phys steps/s) | 50 Hz RL 步速 (steps/s) | 数值稳定 (`finite`) | 显存占用 (MiB / 24124) |
| :--- | :-: | :-: | :-: | :-: | :-: |
| **真实 M1 XHand 右手 + 58mm 方块** (`Euler 100Hz`) | 2048 | 134,648 | 67,324 | ✅ True (`cube_z=301.6mm`) | ~409 |
| **真实 M1 XHand 右手 + 58mm 方块** (`Euler 100Hz`) | **4096** | **173,249** | **86,625** | **✅ True (`cube_z=301.6mm`)** | **~441** |
| **真实 M1 XHand 右手 + 58mm 方块** (`Euler 100Hz`) | **8192** | **207,887** | **103,944** | **✅ True (`cube_z=301.6mm`)** | **~569** |
| **`mjlab` `ManagerBasedRlEnv` 端到端冒烟** (`Cartpole-Balance`) | 4096 | — | **1,024,411** | ✅ True | < 600 |

### 7.0B M1 资产重构与本机 CPU MuJoCo 验收记录（2026-12-22 ✅ PASS）

- **独立代码仓**：`<REPO_ROOT>/`
- **核心产物**：
  - 构建脚本：`scripts/build_xhand_right_rl_mjcf.py`（输入：`xhand_nero_description.urdf`，sha256 前缀自动写入 XML 头）
  - 资产本体：`assets/robots/xhand_right/model.xml` + `meshes/`（24 个视觉 STL + 1 个掌心凸包 STL `right_palm_hull.stl`）
  - 参数常量与 `MjSpec` 封装：`src/xhand_reorient/assets/xhand_right_constants.py`、`xhand_right_cfg.py`、`assets/objects/cube/cube.xml`
  - 验证与交互查看：`scripts/verify_xhand_right_asset.py`、`scripts/view_xhand_right_interactive.py`
  - 渲染验收集：`assets/robots/xhand_right/verify_renders/{01_visual_overview,02_collision_overlay,03_cube_workspace_grid}.png`

#### （1）结构卫生与动力学体征
| 指标 | 实测值 | 验收判定 |
| :--- | :--- | :-: |
| 编译结果（MuJoCo 3.12.0） | `nbody=14, njnt=12, nu=12, ngeom=50, nsite=12`，零警告 | ✅ PASS |
| 12 关节 / 执行器顺序与限位 | 严格对齐 SDK `0..11` 与 `xhand1_manual_limits.json` | ✅ PASS |
| Geom 分组隔离 | Visual `24`（group 2, `contype=0, mass=0`）；Hard Col `19` + Tactile Pad `7`（group 3, `contype=1, condim=4`）；Sites `12`（group 4：5 指尖 + 5 触觉质心 + 掌心 + 腕部 Tag） | ✅ PASS |
| 总质量 / 最小主惯量 | `total_mass = 1.1014 kg`（规格 ~1.10 kg）；`min_diaginertia = 6.139e-07 kg·m²`（全正定） | ✅ PASS |

#### （2）自碰撞扫测与工作面胶囊贴合精度
- **自碰撞扫测**：`zero_open`、`default_cage`、`index_bend = -3°`（直指极限）、`index_bend = -5° + mid_flex 0.5 rad`、`index_bend = +17°` 五组有效姿态全部 **`0` 穿透**；而故意令食指与中指双直指内收至 `-5°` 时，胶囊准确触发指尖互碰 `-3.30 mm`（实测真实 CAD STL 互碰 `-3.02 mm`，**侧向间隙仿真精度误差仅 `0.28 mm`**）。
- **工作接触面胶囊贴合误差**（剔除埋在关节铰链内部的耳片，统计有效操作表面）：
  - 四指远节（`index/mid/ring/pinky_link2`，含硅胶触觉指腹）：中位误差 **`0.71 mm`**，95% 外露 `1.66 mm`；
  - 拇指远节（T30 宽指腹 3 胶囊枕垫 + 2 背壳）：95% 外露 **`0.73 mm`**，最大外露 `3.05 mm`；
  - 四指近节（`mid/ring/pinky_link1` 双胶囊）：中位误差 **`1.12 mm`**，95% 外露 `2.09 mm`。

#### （3）50–64 mm 方块双求解器（500Hz `implicitfast` vs 100Hz `Euler`）重力沉降 3.0s 对比
| 方块边长 (60g) | 500Hz `t0Pen` | 500Hz `Δpos` | 500Hz `MaxPen` | 500Hz 稳态结果 | 100Hz Euler `Δpos` | 100Hz Euler `MaxPen` | 100Hz 稳态结果 | 评价 |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| 50 mm | 0.00 mm | 0.3 mm | 2.20 mm | OK (Sat 2.6%) | 11.9 mm | 3.27 mm | OK (Sat 2.6%) | 略偏小，Euler 下漂移偏大 |
| 54 mm | 0.00 mm | 0.6 mm | 1.53 mm | OK (Sat 2.6%) | 7.8 mm | 2.91 mm | OK (Sat 2.6%) | 可作为 DR 下界 |
| **56 mm** | **0.00 mm** | **0.9 mm** | **1.44 mm** | **OK (Sat 2.6%)** | **5.2 mm** | **2.04 mm** | **OK (Sat 2.6%)** | 推荐候选（极易翻转） |
| **58 mm** | **0.00 mm** | **1.8 mm** | **1.37 mm** | **OK (Sat 2.6%)** | **5.1 mm** | **2.12 mm** | **OK (Sat 2.6%)** | **首选打印尺寸（甜点区）** |
| 60 mm | 0.00 mm | 1.5 mm | 1.34 mm | OK (Sat 6.3%) | 3.2 mm | 1.45 mm | OK (Sat 4.5%) | 稳定饱满，可作为 DR 上界 |
| 64 mm | 1.25 mm | 0.1 mm | 1.25 mm | OK (Sat 4.6%) | 4.5 mm | 1.48 mm | OK (Sat 4.9%) | 初始即轻触 Cage，偏大 |

> **说明**：M2 System ID 完成后已将实测拟合参数回写至 `xhand_right_constants.py` 与 `model.xml`，并复跑全量双求解器方块沉降校验（54–60 mm 仍全部 `t0Pen = 0.00 mm`，500Hz `MaxPen = 1.33–1.50 mm` / 100Hz Euler `MaxPen = 1.46–2.91 mm`，零发散）。

### 7.1 System ID 辨识记录（M2，2026-12-22 ✅ PASS）

- **工具链产物**（位于 `~/Desktop/xhand-reorient-mjlab/`）：
  - 五阶段正交激励规划器：`src/xhand_reorient/sysid/excitation.py`（48.18s / 2409 拍 @ 50Hz：`step_small_med` + `pass_slow_med` + `dynamic_ms_chirp` + 留出 `validation_ms` + `repeat_ms`；离线 MuJoCo 全程自碰撞 `0.000 mm`，预览图 `assets/robots/xhand_right/verify_renders/04_sysid_extreme_poses.png`）
  - 真机安全采集器：`scripts/sysid_collect_xhand_right.py`（C2 柔和回零/停泊 + `PASSIVE_MODE=0` 收尾，三轮全程 50 Hz 零超时 `loop_dt = 20.00 ms, max = 20.56 ms`）
  - 离线耦合拟合器：`scripts/sysid_fit_xhand_right.py`（五指耦合链 SciPy TRF 最小二乘 + 100 Hz Euler 稳定性约束 + 双求解器交叉校验）

#### （1）三档真机控制器 A/B/C 实测对照（`SN 012R320220260204030`, `50 Hz RS485`）

| 实验 ID | 日期 | 真机档位 (`mode/kp/ki/kd/ma`) | 实测最优延迟 | 硬件重复性底噪 | 留出集 RMSE (500Hz / 100Hz Euler) | 关键发现与选型结论 |
| :--- | :--- | :--- | :-: | :-: | :-: | :--- |
| `SYSID-001` | 2026-12-22 | `3 / 80 / 0 / 0 / 400`（MORLA 默认） | **20 ms** (1 拍) | 4.11 mrad | `13.66 / 14.43 mrad`（拟合前 `31.44`） | **暴露隐患**：`J03 index_bend` 因静摩擦几乎堵死（稳态误差 `42.1 mrad`，留出集纹丝不动）；`J00` 下垂 `-37.4 mrad`；远端 `kd=0` 超调 `16–19%` |
| `SYSID-002` | 2026-12-22 | `3 / 150 / 0 / 20 / 500` | — | **2.49 mrad** | *(仅作阶跃对照)* | `J03` 彻底激活（上升 `60 ms`，误差 `18.4 mrad`）、`J00` 下垂减半；但证实现固件 `kd=20` 标度过小，远端方波阶跃超调升至 `33–39%` |
| **`SYSID-003`** | **2026-12-22** | **`3 / 130 / 0 / 120 / 500`（✅ 正式锁定）** | **20 ms** (1 拍) | **3.23 mrad** | **`10.56 / 11.32 mrad`**（关节均值 `9.6 / 10.6 mrad`，拟合前 `20.55`） | **综合最优**：全手 12 关节均灵敏可用（近端上升 `62–65 ms`、超调 `2.3–4.9%`，`J03` 上升 `60 ms`、超调 `4.9%`），连续多正弦下远端零振铃（`5.4–7.8 mrad`），双求解器差距仅 **`0.76 mrad`** |

#### （2）锁定档位（`SYSID-003`: `kp=130, ki=0, kd=120, 500 mA`）12 关节 MuJoCo 辨识参数表（已回写 `model.xml`）
> 固定被动阻尼 `damping = 0.005 N·m·s/rad`，统一传输延迟 `delay = 20.0 ms`（`1` 步 @50Hz = `2` 子步 @100Hz）；对比图归档于 `data/sysid/kp130_kd120_ma500/plots/{01_step_response_overlay,02_heldout_validation_overlay,03_validation_rmse_comparison}.png`。

| ID | 关节名 | `kp` (N·m/rad) | `kv` (N·m·s/rad) | `armature` (kg·m²) | `frictionloss` (N·m) | `forcerange` (N·m) | 拟合前 Val (mrad) | 500Hz Val (mrad) | 100Hz Euler Val (mrad) | 硬件底噪 (mrad) |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 0 | `thumb_bend_joint` | 3.555 | 0.1359 | 0.0019 | 0.0472 | 0.636 | 28.4 | 22.5 | 22.6 | 1.8 |
| 1 | `thumb_rota_joint1` | 9.328 | 0.3304 | 0.0058 | 0.0598 | 1.375 | 23.5 | 9.0 | 10.8 | 5.1 |
| 2 | `thumb_rota_joint2` | 2.376 | 0.0499 | 0.0026 | 0.0145 | 0.500 | 16.7 | 7.5 | 7.8 | 3.2 |
| 3 | `index_bend_joint` | 2.069 | 0.0392 | 0.0015 | 0.0742 | 0.223 | 18.8 | 13.4 | 13.2 | 5.3 |
| 4 | `index_joint1` | 8.653 | 0.3118 | 0.0039 | 0.0350 | 1.369 | 17.4 | 9.2 | 10.0 | 1.9 |
| 5 | `index_joint2` | 1.725 | 0.0329 | 0.0020 | 0.0128 | 0.469 | 18.6 | 5.4 | 7.0 | 3.1 |
| 6 | `mid_joint1` | 9.255 | 0.3469 | 0.0041 | 0.0270 | 1.375 | 18.8 | 9.0 | 10.3 | 2.6 |
| 7 | `mid_joint2` | 1.822 | 0.0378 | 0.0020 | 0.0115 | 0.500 | 19.6 | 5.8 | 7.8 | 2.2 |
| 8 | `ring_joint1` | 9.492 | 0.3564 | 0.0040 | 0.0484 | 1.375 | 19.0 | 9.7 | 10.7 | 2.1 |
| 9 | `ring_joint2` | 1.739 | 0.0327 | 0.0019 | 0.0134 | 0.481 | 19.7 | 7.8 | 9.1 | 2.9 |
| 10 | `pinky_joint1` | 8.836 | 0.3376 | 0.0051 | 0.0458 | 1.367 | 17.9 | 8.7 | 9.4 | 6.0 |
| 11 | `pinky_joint2` | 1.603 | 0.0276 | 0.0019 | 0.0148 | 0.494 | 24.8 | 7.7 | 8.5 | 2.5 |

> **关键 DR 启示（供 M3/M4 使用）**：实测发现 `J00 thumb_bend_joint` 存在约 `-18 mrad` 线束/重力常值偏置，`J03 index_bend_joint` 在 `+9°`（`0.15 rad`）以上存在明显机械阻力衰减；因此 M3/M4 的 Startup DR 建议覆盖 `encoder_bias ±0.02 rad`、`frictionloss 0.5~1.8x`、`kp 0.75~1.35x`、`kd 0.5~1.8x` 与 `delay ∈ {1, 2}` 拍。

### 7.1B Phase 2 人类遥操轨迹数据集与离线清洗质检表（M7 / M8）

| 数据集 ID | 日期 | 模式 | 采集链路与物体 | 原始 / 清洗后时长与段数 | 50Hz 丢帧率 | MuJoCo 最大自碰撞穿透 | 主要动作覆盖与质检结论 |
| :--- | :--- | :-: | :--- | :--- | :-: | :-: | :--- |
| `DEMO-01` | *Phase 2 待采* | 手物配对（默认） | Quest 3 + MORLA `CausalGeoRT/DexPilot` + 真机 `130/120/500` + M6 Gemini 335 + 58mm 24-ArUco 方块 | 目标 `5–15 min`（20–50 段） | 目标 `0%` | 门禁 `< 2.0 mm` | 顺/逆时针转块、任意翻面与换指步态（同时供给 M7 AMP 与 M8 Residual Tracking） |
| `DEMO-02` | *规划中* | 手物配对 | 同上 + 笔 / 螺丝等新物体 | 目标 ≥ 10 段完整周期轨迹 | 目标 `0%` | 门禁 `< 2.0 mm` | 扩展灵巧技能示范（供 M8 `pen_spin` / 拧螺丝 Residual RL） |

### 7.2 仿真训练与消融实验记录（Phase 1 M3–M4 / Phase 2 M7–M9）

| 实验 ID | 日期 | 阶段 | 核心改动（相对上一基线） | Obs / Act | 关键仿真指标（转速/达标数 / 存活步 / 饱和率） | 结论与学到的物理规律 |
| :--- | :--- | :-: | :--- | :--- | :--- | :--- |
| `EXP-001 (v1/v2 迭代)` | 2026-12-23 | M3 | 病理排查：`v1`（100Hz Euler, `solref=0.01`, 掌根生成, `torque=-4.0`）陷入静止托碗（`0.03 rev`, `-360`）；`v2`（修 `200Hz implicitfast` + `cup_2`, 但 `angvel_z=10, std` 无上限 + 盲转踢击）单次拨动后锁死（CPU `0.17 rev` / 62°） | 36D GRU / 12D | `v1`: 0.03 rev; `v2`: GPU名义 0.34 rev / CPU 0.17 rev（t=5.7s 后静止） | 暴露并闭环 `PIT-010 / PIT-011 / PIT-012` 三项核心机理，为 `v3` 一举突破奠基 |
| **`EXP-001` (`v3` 基线 ✅)** | **2026-12-23** | **M3** | **单轴 Z 盲转纯 RL 锁定基线**（`XHandRight-BlindSpinZ-50Hz`, 200Hz `implicitfast`, `cup_2`, `action_scale=0.75`, `angvel_z=+25, cage=-50, torque=-0.3, action_hf=-5.0`, 14 项 M2 DR + 20/40ms 延迟, `GRU256+MLP(512,256,128), gamma=0.995, T=48, std<=0.8`, 1000 iter = 196.6M 步 / 45 min） | **36D GRU / 12D** | **训练末期**：`MeanRew=+621.2`, `4.42 圈/20s`, `std=0.14`, `Sat=1.76%`, `0 NaN`<br>**GPU 名义(64 env)**：存活 **`90.6%`** (`915步`), **`5.44 圈/20s`** (max `6.26`), `1.88 rad/s`, `Sat=0.79%`, `Jerk=0.017 rad`<br>**GPU 全 DR(64 env)**：存活 **`78.1%`** (`803步`), **`4.25 圈/20s`** (max `6.35`), `1.68 rad/s`, `Sat=1.34%` | **✅ 远超 M3 `≥ 3 圈/20s` 门禁**！12-DOF XHand 在零视觉、全 M2 动力学/摩擦/延迟 DR 下自发涌现节拍器般均匀的多指循环换指步态；数据与录像归档于 `data/eval/exp001/` |
| `EXP-002` | *待执行* | M3 | 消融 1：去掉 `qpos_error` 观测（36D → 24D） | 24D GRU / 12D | — | — |
| `EXP-003` | *待执行* | M3 | 消融 2：去掉 `action_hf`（Jerk 权重置 0） | 36D GRU / 12D | — | — |
| `EXP-004` | *待执行* | M3 | 消融 3：去掉 M2 `20 ms` 延迟队列与摩擦/力矩 DR | 36D GRU / 12D | — | — |
| `EXP-005` | *待执行* | M3 | 消融 4：`palm_detach ∈ {0.0, 0.2, 0.5}` 与方块边长 `{54, 58, 60} mm` 对比 | 36D GRU / 12D | — | — |
| `EXP-006` | *待执行* | M4 | 纯 RL 全 $SO(3)$ Cube Reorient 基线（`XHandRight-Reorient-50Hz`） | 45D GRU / 12D | — | — |
| `EXP-007` | *规划中* | M7 | **Phase 2 A/B**：`EXP-006`（或 `EXP-001`）+ AMP（`DEMO-01`, $w_{\text{amp}}$ 扫参）+ Demo-RSI | 45D GRU + 78D AMP / 12D | — | — |
| `EXP-008` | *规划中* | M8 | 手物配对轨迹 Residual Tracking RL（`wuji-mjlab/pen_spin` 范式） | Phase + Obs / 12D Residual | — | — |
| `EXP-009` | *规划中* | M9 | 5×3 指尖触觉（+15D）+ AMP 抗 1s 视觉黑屏三方对比 | 60D GRU / 12D | — | — |

### 7.3 Sim2Sim 与真机部署测试记录（M3 / M5 / M6 / M7 / M8 / M9）

| 测试 ID | 日期 | 模型 Checkpoint | 环境（CPU MuJoCo / 实机） | Parity 最大误差 | 实测表现（连转次数 / 掉落原因 / 环路耗时 ms / 安全包络） | 归因与下轮改进 |
| :--- | :--- | :--- | :--- | :-: | :--- | :--- |
| **`SIM2SIM-001`** | **2026-12-23** | `EXP001_BlindSpinZ_v3/model_999.pt` | **独立 CPU MuJoCo (`500Hz implicitfast`) + M2 `20 ms` (1 拍) 延迟** | *(M5 做 ONNX Parity)* | **存活 `1000/1000` 步（0 掉落）**，平均角速度 **`+1.964 rad/s`（112.5°/s）**，20 s 总计 **`6.251 圈`（2250°）**；8 帧网格核查每 `2.85 s` 匀速转 `+0.92 ± 0.02` 圈，蓝面全程水平朝上零翻滚、零穿模（归档 `data/eval/exp001/sim2sim_500hz.{mp4,png}`） | **✅ 零掉分甚至超越 GPU 名义均值（5.44 → 6.25 圈）**！证明 `200Hz implicitfast + solref=(0.02,1.5) + M2 DR` 彻底消除求解器作弊；下一步做消融与首次真机闭环 |
| **`DEPLOY-001a`（空手演练 ✅）** | **2026-12-23** | `blind_spin_v3.{onnx,npz}` | 实体 XHand 右手（`xhand-robot`, `kp=130, kd=120, 500 mA`, 空手 10 s） | **`1.19e-6`**（500 步 PyTorch vs ONNX） | `500/500` 拍、`0` 报错、`0` 限幅；`io=10.26 ms`、`cur_sat=0.38%`、`tipMaxT=27°C`；空手 2 s 后因无物体阻力自发降速停摆；顺手修复单线程 BLAS 使推理尾延迟降 32×（`p95=0.14 ms`）（归档 `data/eval/exp001/air_test_20261223_211553/`） | **✅ 实机安全底座与 50 Hz 闭环全部打通**，准备放实体方块测试 |
| **`DEPLOY-001b`（魔方 5 轮首测 ⚠️ 定位物理卡角）** | **2026-12-23** | `blind_spin_v3.{onnx,npz}` | 实体 XHand 右手（`xhand-robot`, `kp=130, kd=120, 500 mA`, **标准三阶魔方**, 5 轮 × 20 s = 5000 拍） | **`1.19e-6`**（Sim2Sim `6.26–6.30 rev`） | **硬实时完美**：5 轮 `5000/5000` 拍 **`0` 超时**（`dt_max = 20.62–20.78 ms`、`inf_p95 = 0.34–0.37 ms`、`0` 限幅）；Run 1 偶发 3 拍高载毛刺自愈，其余 4 轮共 `1` 拍报错。<br>**运动特征**：稳定跑出与 Sim2Sim 同形同相的 `0.92–0.97 Hz` 五指周期步态（比仿真 `1.33 Hz` 慢 ~30%），`qpos_error ≈ 80 mrad` 准确驱动闭环。<br>**暴露实机失败模式（见实拍 `thumb_snag_hardware.jpg` 与 `real_vs_sim_analysis.png`）**：大拇指硅胶触觉垫下沿外凸台阶 + 下方 `J02` 金属铰链凹槽极易钩挂魔方锐棱与块缝，导致 `J01` 滞后 `-131~-210 mrad` 且电流冲顶 **`1741–2000 mA`**；脱扣瞬间蓄积弹力将魔方猛推至手腕/掌根侧，随后四指因几何不可达 + 盲转极限环继续原地空转（如 Run 3 `6–16 s` 与 Run 5 `14–20 s` 食/中/无名指残差跌至 `-1~-8 mrad`） | **根因已完全闭环（`PIT-013 / PIT-014`）**：(1) 换用已生成的 `58 mm R3.0` 光滑一体 PLA 方块消除魔方尖棱与块缝；(2) 给拇指铰链凹槽加极薄柔性顺滑过渡贴片；(3) 支架前倾 `5°–8°` 抗手腕滑移；(4) 标定固件 `tor_max` 真实堵转电流映射并在 M4 接入视觉位置反馈 + 拇指卡滞/高电流抑制 |

---

## 8. 踩坑与故障排查库（Pitfall & Debug Log）

> 沿用 MORLA 风格：`症状 → 根因 → 修法 → 验证前后数值`

- **`PIT-001`（已提前拦截）**：`xhand_description/urdf/xhand/xhand_right.urdf` 不可用于物理仿真。
  - **症状**：无任何视觉与碰撞体，且关节写死 `damping="1" friction="1"`，旧坐标需 `index_bend_sign=-1`。
  - **修法**：按 ADR-001 切换至 `xhand_nero_description.urdf` 右手子树重构 `xhand_right_rl.xml`。
- **`PIT-002`（已解决 @M1）**：`xhand_nero_description.urdf` 原始厂商文件含 34 个秩 1 退化惯量（六分量全 `1e-11`），且 `xnero_dual.xml` 含 600 个 0.5mm 触觉微球。
  - **修法**：`build_xhand_right_rl_mjcf.py` 剥离全部 600 微球与固定虚连杆，对 13 个实体连杆 3×3 惯量矩阵做特征分解正定化，验证 `min_diaginertia = 6.139e-07 kg·m²`。
- **`PIT-003`（已解决 @M1，高频 MuJoCo 引擎深坑）**：固定基座（桌面支架）灵巧手手掌 `right_hand_link` 与其 5 个直接子指根连杆发生严重自碰撞。
  - **症状**：零位与 Cage 姿态下出现 8 处自穿透（`thumb_bend ↔ palm -21.88mm`、`index_bend ↔ palm -18.85mm`、`mid/ring/pinky_link1 ↔ palm -8.3~-9.1mm`）。
  - **根因**：MuJoCo 的自动“父子连杆碰撞屏蔽”仅在两连杆均为动态体（`weldid > 0`）时生效；`right_hand_link` 焊死在 `worldbody` 上属于静态体（`weldid = 0`），因此 MuJoCo 不会自动过滤手掌与直接插在掌骨槽内的指根连杆之间的碰撞！
  - **修法**：在 `<contact>` 中显式添加 7 组 `right_hand_link` 与直接指根/万向节连杆的 `<exclude>`，同时**刻意不屏蔽** 5 个远端指尖 `link2` 与手掌的碰撞（确保指尖卷曲碰掌心时物理真实）。
  - **验证前后**：零位/Cage 自碰撞数 `8 / 7 → 0 / 0`。
- **`PIT-004`（已解决 @M1）**：收紧初始 Cage 姿态后，56–60 mm 方块在 `t=0` 生成瞬间已穿透手指 `3.7–6.9 mm`。
  - **症状**：`audit_cube_workspace` 显示 58mm/60mm 峰值穿透 `5.51 / 6.89 mm`，且力矩瞬时饱和跳升至 `27.5%`。若带入 RL 训练，每个 episode reset 第 1 步都会给方块施加虚假弹性爆发冲量！
  - **修法**：微调 `REORIENT_DEFAULT_JOINT_POS` 与方块生成坐标（掌面上方 `8 mm`、向掌心略移），并在验证脚本中加入强制门禁 `t0Pen < 0.2 mm`。
  - **验证前后**：54/56/58/60 mm 初始穿透 `1.81 / 3.70 / 5.51 / 6.89 mm → 全部 0.00 mm`，全程峰值穿透降至 `1.34–1.53 mm`。
- **`PIT-005`（已定位 @M0，RS485 50 Hz 铁律）**：XHand RS485 在 `send_command()` 后追加 `read_state(id, True)` 会把环路耗时翻倍至 `20.36 ms`，且刚 `open_serial()` 的首帧易出 `CRC error 1501070`。
  - **症状**：50 Hz 节拍下 `send_command + read_state(True)` 出现 `118/150` 超时；首次连接后立即 `read_state(True)` 报一次 CRC 错误。
  - **根因**：`send_command()` 本身耗时 `10.2 ms` 且会自动带回最新全手状态刷新 SDK 缓存；再调 `read_state(id, True)` 会多发一次 `10.2 ms` 串口事务。
  - **修法**：所有 M2/M6 真机脚本打开串口后先丢弃/重试 3–5 帧预热，控制循环内**只用 `send_command() + read_state(id, False)`**。
  - **验证前后**：50 Hz 超时率 `118/150 (78.7%) → 0/150 (0.0%)`，误码 `0/800`。
- **`PIT-006`（已提前拦截 @M0）**：MORLA `xhand_control_ros2.cpp` 默认 `update_rate = 10.0 Hz`。
  - **症状**：若按默认参数启动 ROS2 驱动，`/right_hand/driver/xhand_state` 仅 10 Hz 发布，会导致 50 Hz RL 策略连续 5 步看到过期观测。
  - **修法**：M2/M6 启动驱动时必须显式传参 `update_rate:=50.0`（或 `80.0`），并在部署端校验状态时间戳新鲜度 `< 30 ms`。
- **`PIT-007`（已解决 @M0，GPU 机装包与 `mujoco_warp 3.11` API）**：
  - **症状**：(1) `uv` 直连 `files.pythonhosted.org` / `download.pytorch.org` 下载 `scipy`/`torch` 超时；(2) `mjw.put_data(..., nconmax=nworld*24)` 触发 `50.7 GB` 显存 OOM。
  - **修法**：(1) `uv pip install` 锁定 `--default-index https://pypi.tuna.tsinghua.edu.cn/simple --extra-index-url https://mirrors.nju.edu.cn/pytorch/whl/cu128`；(2) `mujoco_warp 3.11.0` 中 `nconmax` 为**单环境**接触上限（全局上限参数名为 `naconmax`），设为 `nconmax=24, njmax=96` 后 8192 并行仅占 `569 MiB` 显存。
- **`PIT-008`（已解决 @M2，Sim2Real 关键发现）**：MORLA 默认遥操作档位（`kp=80, kd=0, tor_max=400 mA`）直接用于掌内 RL 会导致 `J03 index_bend_joint` 静摩擦堵死。
  - **症状**：`SYSID-001` 实测中 `J03` 在 `0.10→0.19 rad` 多正弦指令下全程纹丝不动（稳态误差 `42.1 mrad`），同时 `J00` 出现 `-37.4 mrad` 下垂、远端四指因 `kd=0` 超调 `16–19%`。
  - **根因**：`J03` 侧摆行程极窄且静摩擦偏大，`kp=80` 乘小角度误差产生的电流不足以破静摩擦；`kp/kd` 在 XHand 固件内为 `0–255` 无量纲参数。
  - **修法**：通过三档真机对照锁定 `mode=3, kp=130, ki=0, kd=120, tor_max=500 mA`（`ADR-009`），并在 MuJoCo 中用实测 12 关节动力学 + `20 ms` 延迟精准复刻。
  - **验证前后**：`J03` 响应从堵死恢复为 `60 ms` / 超调 `4.9%`，全手留出验证 RMSE 从 `31.44 mrad`（未辨识）收敛至 **`10.56 mrad`**（100Hz Euler `11.32 mrad`）。
- **`PIT-009`（已记录 @M2）**：SysID 拟合发现 `J00 thumb_bend_joint` 存在约 `-18 mrad` 线束/重力常值下垂，且 `J03 index_bend_joint` 在 `> +0.15 rad`（`+8.6°`）后机械阻力增大。
  - **修法**：M3/M4 训练在 Startup DR 中显式包含 `encoder_bias ±0.02 rad` 与 `frictionloss 0.5~1.8x`，且不依赖 `index_bend > 0.15 rad` 的极限外展（并在 `JointPositionOffsetEMADelayAction` 硬钳 `J03 <= +0.20 rad`）。
- **`PIT-010`（已解决 @M3，`EXP-001 v1 → v2` 关键物理根因）**：100 Hz 显式 Euler（`dt=0.01s`）搭配 `cube.xml` 默认 `solref=(0.01, 1.0)` 在 XHand M2 高刚度执行器（`kp≈9.5, kv≈0.356`）下触发静止接触抖动与握拳爆发。
  - **症状**：即使 `play=True`（平掌、零动作、零 DR），方块静止在掌面仍持续高频微弹跳（`off_sq = 0.90–2.05 rad²/s²`），且合拢手指时 50/60mm 方块偶发被弹飞 `2.6–3.9 m`！
  - **根因**：(1) `cube.xml` 的 `solref_timeconst = 0.01 s` 与 `model.xml` `0.015 s` 均分后为 `0.0125 s < 2·dt (0.02 s)`，违背 MuJoCo 接触阻尼 Nyquist 稳定准则；(2) XHand 近端 `kv=0.356` 与 `armature=0.004` 在 `dt=0.01` 显式 Euler + 1.8× DR 下阻尼比 `kv·dt/I` 高达 `2.13 > 2.0`。
  - **修法**：统一手与方块碰撞体 `solref="0.02 1.5"` 且手部 `priority="1"`；GPU 仿真切为 **`200 Hz implicitfast (dt=0.005 s, decimation=4)`**（策略仍严格 50 Hz）。
  - **验证前后**：平掌静止 `off_sq` 从 `2.05 → 0.0006`（**降幅 >3000×**），握拳零弹飞，且 GPU 吞吐因消除求解器卡顿反而从 `60k → 80k steps/s`。
- **`PIT-011`（已解决 @M3，`EXP-001 v1 → v2` 几何与量纲根因）**：原初态将方块放在掌根（距指尖 `10–11 cm`），叠加 `action_scale=0.5` 与过重 `torque=-4.0` 导致策略陷入“静止托碗”局部最优。
  - **症状**：`v1` 训练 139 iter 后 `Mean action std` 坍缩至 `0.36`、`fingertip_contact_count = 0.0004`、`spin_angvel_z = 0.03 rad/s`。
  - **根因**：XHand 每指仅 2 个屈伸关节，掌根生成导致 `a=+1.0` 时指尖仍距方块 `6.2–8.5 cm`，而 `kp≈9` 只要轻压方块就产生 `sum((tau/limit)^2)≈2.2`，乘 `-4.0` 即每秒倒扣 `-8.8` 远超早期探索收益。
  - **修法**：升级为五指等距指尖杯初态 `cup_2`（五指距方块中心 `53–57 mm`, `t0Pen=0.00 mm`），`action_scale` 调至 `0.75`，并将 `torque` 校准为 `-0.3`（对标 XHand 刚度）。
- **`PIT-012`（已解决 @M3，`EXP-001 v2 → v3` 周期步态涌现关键）**：无视觉盲转训练期若放任 `std` 膨胀（`entropy_coef=0.002`, `std` 无上限）并开启随机外力踢击，策略会用随机噪声作弊抖动方块，确定性部署时 5 秒后完全冻结。
  - **症状**：`v2` 满训 1000 iter 时 `std` 膨胀至 `0.86`、训练期仅 `0.33 rev`；确定性 CPU Sim2Sim 8 帧回放肉眼可见 `t=5.7s` 后手指彻底锁死，总转角停在 `0.17 rev`（62°）。
  - **修法**：(1) 将 `angvel_z` 升至 `+25.0`、`cage_escape` 降至 `-50.0`（转 1 圈 `+157` 压过掉块风险 `-52`）；(2) 移除盲转期随机速度踢击（留待 M4 视觉任务）；(3) Recurrent PPO 升级 `GRU(256)+MLP(512,256,128)`、`gamma=0.995`、`num_steps_per_env=48`（`0.96s` BPTT）、`entropy_coef=0.0005` 且硬封顶 `std_range=(0.10, 0.80)`。
  - **验证前后**：`Mean reward` `-46.7 → +621.2`，`std` `0.86 → 0.14`，CPU 500 Hz Sim2Sim 确定性连续旋转 **`0.17 圈 → 6.25 圈 / 20 s`（36× 提升）**！
- **`PIT-013`（已定位 @M3 `DEPLOY-001b`，高价值实机 Sim-to-Real 几何+动力学发现）**：真机大拇指触觉垫下沿外凸台阶与 `J02` 金属铰链凹槽钩挂魔方棱角，触发 `J01` 蓄力 `2000 mA` 弹射至手腕侧。
  - **症状**：5 轮 20 秒三阶魔方实测中反复出现卡顿：每次卡住时 `J01 thumb_rota_joint1` 跟踪滞后高达 `-131 ~ -210 mrad`，实测电流飙升至 **`1741 ~ 2000 mA`**（占 `>500 mA` 比例 `62–69%`，温升 `temp_raw` 从 `10267` 爬升至 `14378`）；随后硅胶变形脱扣，突然爆发的弹力将魔方猛推向手腕方向脱离工作区（实拍证据：`xhand-reorient-mjlab/data/eval/exp001/real_runs/thumb_snag_hardware.jpg`，波形对比：`real_vs_sim_analysis.png`）。
  - **根因（四重叠加）**：
    1. **硬件几何建模 Gap**：XHand 1 真机 `thumb_rota_link2` 黑色硅胶触觉指腹下沿相对外壳外凸约 `2–3 mm` 形成高摩擦悬挑唇边，紧邻下方是 `~4–5 mm` 深的裸露 `J02` 金属 U 形铰链凹槽；而 M1 `model.xml` 使用光滑胶囊过渡，未建模该钩挂台阶；
    2. **测试物锐棱与块缝放大**：三阶魔方 3×3 块间缝隙和 `~1–1.5 mm` 尖棱极易嵌进硅胶唇边与金属凹槽；
    3. **固件 `tor_max` 并非硬电流上限**：下发 `tor_max = 500` 时近端 `J01/J08` 在堵转瞬间仍可输出高达 `1900–2000 mA`，卡死时 `kp=130 × 0.21 rad` 蓄积巨大势能，脱扣形成“弹弓效应（Stick-Slip Snap-Through）”；
    4. **手掌水平摆放无重力防回溜**：方块一旦受向后冲量，水平掌面缺少向前倾的重力回正分量。
  - **修法与验证计划**：
    1. **物体替换**：改用已生成的 **`58 mm R3.0 mm` 一体光滑圆角 3D 打印 PLA 方块**（`xhand_cube_58mm_r3.stl`）消除块缝与尖棱；
    2. **物理消障**：在拇指 `thumb_rota_link1` 到触觉垫下沿之间贴一条窄柔性顺滑过渡膜/哑光特氟龙带（不遮盖指腹主触觉面，仅封平下红框凹槽与上红框下沿台阶）；
    3. **支架微前倾**：将桌面支架向指尖方向前倾 `5°–8°`（仍在训练 Reset DR `pitch ∈ (-0.15, +0.10) rad` 内）抑制向手腕滑移；
    4. **控制与训练治本**：实测标定固件 `tor_max ∈ {200, 300, 400, 500}` 堵转电流上限；部署侧加入 `J01` 堵转软泄力防弹射护栏；在 M3/M4 仿真中提高拇指大电流/卡滞惩罚并在拇指根部补入更真实几何/摩擦 DR。
- **`PIT-014`（已定位 @M3 `DEPLOY-001b`，盲转策略物理边界确认）**：方块被推至手腕/掌根侧后，四指指尖够不到方块但仍在原地持续空转。
  - **症状**：Run 3（`6–16 s`）与 Run 5（`14–20 s`）在 `J01` 高电流弹射后，食/中/无名指跟踪残差骤降至 `-1 ~ -8 mrad`（空挥），但整手仍以 `~1.3 Hz` 持续摆动。
  - **根因**：(1) XHand 四指仅 2 节屈伸，手腕/掌根区落在 `cup_2` 指尖包络后方（`PIT-011` 物理不可达）；(2) M3 盲转无物体位置观测，且训练未含腕部回捞课程，GRU 在 `action_history` 与 `J11`（`-140 mrad`）自激下维持无视觉极限环。
  - **修法**：这是纯盲转（M3）的固有边界；除通过 `PIT-013` 防止向手腕弹射外，根本解法是按既定路线推进 **M4 + M6（Gemini 335 视觉闭环）** 引入 `cube_pos_palm` 位置观测与偏移回拨恢复训练，并在实机盲转脚本中增加“连续 2 s 主驱指残差低于空载阈值自动暂停”安全检测。
- *(后续在 M3 消融/复测及 M4–M9 中遇到的所有问题持续追加于此)*
