# FLARE：吊载四旋翼强化学习控制

FLARE 训练一个策略，让带绳索吊载的四旋翼在复杂动力学下稳定通过三维 waypoint，并对齐指定航向。策略在 100 Hz 输出“期望姿态四元数 + 归一化总推力”，由 PX4 风格的姿态/角速度内环和 Quad-X 分配执行；部署时同一接口通过 MAVROS 发送给 PX4。

项目的目标不是用强化学习在线调 PID，而是学习一个能适应载荷、绳长、电机和机体差异的高层飞行策略。

## 它由哪些部分组成

```text
waypoint / yaw command
          │
          ▼
  RL Actor: 56 observations -> 5 actions
          │  desired q_d + collective thrust u
          ▼
Genesis: PX4-style inner loops + payload physics
          │
          ├─ PPO training / performance curriculum
          ├─ reproducible headless evaluation
          └─ MAVROS node -> PX4 deployment
```

主要入口：

| 文件 | 用途 |
|---|---|
| `waypoint_passing_train.py` | 新训练、断点恢复和一次性课程迁移 |
| `waypoint_passing_eval.py` | 可视化、固定场景/泛化场景的严格评估 |
| `envs/scenario1_env.py` | Genesis 吊载环境、奖励、终止与随机化 |
| `config/envs/s1_env_config.yaml` | 物理范围、观测、奖励、课程配置 |
| `config/train/s1_train_config.yaml` | PPO、网络和 accepted checkpoint 门槛 |
| `deployment/mavros_rl_node.py` | ROS1/MAVROS 在线推理节点 |

## 策略接口

- Actor：`56 -> [256, 256, 128] -> 5`，Critic：`67 -> [256, 256, 128] -> 1`。
- 观测/动作 schema：v4，坐标为 ENU/FLU，四元数顺序 `wxyz`。
- 原始动作：`[raw_thrust, raw_qw, raw_qx, raw_qy, raw_qz]`。
- 解码后动作：归一化总推力 `u` 与期望姿态 `q_d`；最大期望倾角限制为 25°。
- Actor 不读取真实质量、惯量、轴距、KV 或电机延迟；这些量仅作为 Critic 特权信息或隐藏域随机化，因此策略必须通过运动响应泛化。

完整契约由 `utils/policy_contract.py` 统一校验。训练、评估和部署不能混用不同 schema 的 checkpoint 与配置。

## 训练范围

最终宽泛化课程覆盖：

| 项目 | 范围 |
|---|---|
| 机体质量 | 0.20–0.85 kg |
| 吊挂质量 | 0.05–0.30 kg |
| 绳长 | 0.20–1.50 m |
| 轴距 | 250–550 mm |
| 电机 KV | 960–2550 KV |
| 静态动力能力 | 0.65–1.70 倍 |
| 转动惯量 | 标称值的 0.35–5.00 倍 |
| 电机滞后 | 0–60 ms，另有 0–3 step 动作延迟 |

KV 在仿真中不是直接等同于推力：静态推进能力由 `motor_strength` 表示，KV 用于缩放电机响应时间常数。轴距则通过 Quad-X 的等效差动推力力臂建模。

## 课程与“模型合格”

训练按 51 个 performance-gated stages 逐步加入 command、初始扰动、质量、绳长、延迟、空中载荷变化、惯量和宽泛化。只有在最终阶段连续三次满足下列 frontier 指标，才会写出 `model_accepted.pt`：

```text
RMSE <= 0.65 m
settled waypoints >= 3.0 / episode
termination rate <= 0.02
mean yaw error <= 10 deg
```

`model_best.pt` 和最后一个 `model_<iteration>.pt` 都不是部署认证结果；正式评估应使用 `model_accepted.pt`。

## 快速开始

请使用项目的 Conda 环境。设置 `MPLCONFIGDIR=/tmp` 可以避开无写权限的 matplotlib 缓存告警。

```bash
cd /home/bill/Flare_siyuanshu

# 单元测试
MPLCONFIGDIR=/tmp /home/bill/anaconda3/envs/flare/bin/python \
  -m unittest discover -s tests

# 新训练；默认 512 并行环境
MPLCONFIGDIR=/tmp /home/bill/anaconda3/envs/flare/bin/python \
  waypoint_passing_train.py -B 512 --max_iterations 1600 --seed 1 --device cuda:0
```

断点恢复必须使用同一个 run 的 managed checkpoint，且保持原始 `num_envs` 与 seed：

```bash
MPLCONFIGDIR=/tmp /home/bill/anaconda3/envs/flare/bin/python \
  waypoint_passing_train.py \
  --resume logs/<run>/model_<iteration>.pt \
  --max_iterations <total_updates> --device cuda:0
```

当前已迁移的宽泛化 run、恢复方法和最新状态见 [AI_HANDOFF.md](AI_HANDOFF.md)。不要对已迁移 run 重复传 `--expand-generalization-v1`。

## 严格评估

```bash
MPLCONFIGDIR=/tmp /home/bill/anaconda3/envs/flare/bin/python \
  waypoint_passing_eval.py \
  --log_dir logs/<run> --ckpt model_accepted.pt \
  --suite all --num-envs 256 --episodes 512 --seed 1 --strict \
  --output logs/<run>/evaluation_seed1.json
```

建议对 seed 1–5 分别运行。任何 seed 失败都不应部署。`all` suite 包含 nominal、质量/惯量/绳长极值、轴距、KV、电机滞后、延迟、传感器噪声、空中质量变化、组合最坏情况及 held-out stress case。

## 部署

部署由 `deployment/mavros_rl_node.py` 完成，输入为机体 odometry、payload odometry 和 waypoint path，输出为 `/mavros/setpoint_raw/attitude` 的 `AttitudeTarget`。该节点不解锁、不切飞行模式；必须先在 SITL、再在有保护的硬件流程中验证。

部署前请完整阅读 [deployment/README.md](deployment/README.md)。尤其注意：部署配置默认 15° tilt guard，比训练时的 25° 更保守，因此需要在相同 guard 下重新验收。

## 当前状态

当前训练已进入 `generalization_1.00` 最终阶段，但尚未生成 `model_accepted.pt`。最新问题集中在宽泛化条件下的终止率与 yaw 指标。详细恢复命令、最近指标和后续诊断顺序请看 [AI_HANDOFF.md](AI_HANDOFF.md)。

## 版本控制与产物

`logs/`、checkpoint、TensorBoard 文件、`__pycache__/` 都是本地产物，已被 `.gitignore` 忽略；忽略规则不会删除现有训练数据。请在清理 checkpoint 前确认不再需要恢复或对比该 run。
