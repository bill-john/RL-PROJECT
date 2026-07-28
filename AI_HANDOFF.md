# FLARE：给下一位 AI 的交接说明

> 更新日期：2026-07-28
>
> 工作目录：`/home/bill/Flare_siyuanshu`
> 先读本文件，再修改训练、课程或部署逻辑。

## 1. 一句话说明项目在做什么

FLARE 用 Genesis 训练一个强化学习策略，让**带绳索吊载的四旋翼**在随机动力学条件下，稳定地让 payload 依次抵达三维 waypoint，并跟踪 waypoint 指定的 yaw。训练好的策略最终通过 MAVROS 向 PX4 发送“期望姿态四元数 + 归一化总推力”；它不直接取代 PX4 的姿态/角速度内环。

这不是“用 RL 调 PID 参数”：RL 学的是每个 100 Hz 时刻的高层姿态/推力动作；仿真中和实机上仍由 PX4 风格的内环把该动作变成电机输出。

## 2. 现在进行到哪里

当前有效训练目录：

```text
logs/s1_waypoint_passing_2026-07-27_23-29-09-804907
```

- 课程：`50:generalization_1.00`，即所有课程因子均为 1.0。
- 目标：训练到总计 2400 次 PPO update。
- 最新已落盘 numeric checkpoint（检查时）：`model_2000.pt`。
- `training_management.jsonl` 已记录到 iteration 2007，说明训练当时仍在运行；**不要在原进程未停止时再启动 resume**。
- 不存在 `model_accepted.pt`，当前策略尚未达到交付门槛。

最近一个滚动 256-episode 窗口（iteration 2007）的关键数值：

```text
frontier RMSE                 0.586 m   (门槛 <= 0.65，满足)
frontier settled waypoints    2.969     (门槛 >= 3.0，略差)
frontier termination rate     0.065     (门槛 <= 0.02，未满足)
frontier yaw error           10.69 deg  (门槛 <= 10，未满足)
```

因此，当前的主要问题是宽泛化终态下的终止率和 yaw，而不是 PPO 数值稳定性。不要因为 mean reward 看起来不错就认为模型已经可部署。

如果训练停止，先找最新完整 checkpoint，再普通恢复：

```bash
cd /home/bill/Flare_siyuanshu
latest=$(ls -1t logs/s1_waypoint_passing_2026-07-27_23-29-09-804907/model_[0-9]*.pt | head -1)
MPLCONFIGDIR=/tmp /home/bill/anaconda3/envs/flare/bin/python \
  waypoint_passing_train.py \
  --resume "$latest" --max_iterations 2400 --device cuda:0
```

当前 run 已做过 `--expand-generalization-v1` 迁移。恢复时**绝不能**再附加该参数，也不要再使用 `--append-inertia-course-v1` 或 `--inertia-finetune-v1`。

## 3. 策略和控制边界（不要破坏）

```text
Actor observation (56) -> Actor (56 -> 256,256,128 -> 5)
    -> decode [raw thrust, raw quaternion]
    -> desired q_d(wxyz) + collective thrust u
    -> PX4 attitude/rate control + Quad-X mixing (Genesis)
    -> payload dynamics
```

- 控制频率：100 Hz。
- Actor 动作：5 维 `[raw_thrust, raw_qw, raw_qx, raw_qy, raw_qz]`。
- `decode_policy_action()` 统一执行 thrust mapping、四元数归一化、25° 倾角投影；训练、评估、部署必须共用该语义。
- 观测/动作契约：schema v4、ENU/FLU、四元数 `wxyz`。定义与校验见 `utils/policy_contract.py`。
- Critic 有 67 维输入：Actor 的 56 维加 11 维仿真特权参数。Actor 看不到质量、惯量、轴距、KV、真实电机参数。
- schema v3 checkpoint 只适用于旧的零 yaw 行为；不能当作 v4 yaw 策略使用。

关键文件：

```text
envs/scenario1_env.py           Genesis 环境、奖励、终止、域随机化
utils/px4_control.py            动作 decoder、PX4 风格姿态/角速度控制、Quad-X 分配
utils/managed_runner.py         PPO 训练、checkpoint、accepted gate、日志
utils/performance_curriculum.py  串行 performance curriculum
utils/safe_ppo.py               PPO 的 KL/LR/std/非有限数保护
waypoint_passing_train.py       新训练、resume、一次性课程迁移
waypoint_passing_eval.py        headless benchmark、严格验收、可视化
deployment/mavros_rl_node.py    ROS1/MAVROS 推理节点
```

## 4. 已训练的泛化范围及其含义

最终 `generalization=1.0` 时，每个 environment、每回合随机化：

```text
vehicle mass             0.20--0.85 kg
payload mass             0.05--0.30 kg
cable length             0.20--1.50 m
wheelbase                0.25--0.55 m
motor KV                 960--2550 KV
motor strength           0.65--1.70
inertia scale            0.35--5.00
motor lag                0--60 ms（并按 KV 缩放）
action latency           0--3 个 policy step
```

实现限制必须如实理解：

- 轴距通过 Quad-X 的**差动推力力臂**等效，Genesis 的每环境 URDF 电机位置没有真的移动。
- KV 本身不足以唯一决定推力，因此静态能力由 `motor_strength` 表示；KV 只影响响应速度：`tau_effective = tau_sampled * sqrt(1700 / KV)`。
- 质量变化、惯量、KV 等不进入 Actor；泛化能力来自对闭环运动响应的适应，不是策略读取了真值。

## 5. 课程与验收逻辑

共有 51 个 stage：

```text
0--5    command
6--10   initial_state
11--15  vehicle_mass
16--20  payload_mass
21--25  motor_strength
26--30  cable_length
31--35  latency
36--40  mass_change
41--45  inertia
46--50  generalization
```

每类通常按 `0.20, 0.40, 0.60, 0.80, 1.00` 推进；`command` 还包括 0.00 起点。课程的满难度通过需要 frontier 指标满足：RMSE <= 0.65 m、settled waypoint >= 3.0、termination <= 0.03、mean yaw error <= 12°，连续两次。

最终 `model_accepted.pt` 更严格：所有因子为 1，frontier RMSE <= 0.65 m、settled waypoint >= 3、termination <= 0.02、frontier yaw <= 10°，并连续通过三次。代码位置：`utils/managed_runner.py` 和 `config/train/s1_train_config.yaml`。

## 6. 下一位 AI 的建议工作顺序

1. 确认原训练进程是否结束；若结束，从最新 numeric checkpoint 普通 resume 到 2400。
2. 读取 `training_management.jsonl` 的最后多个**已评估** 256-episode 窗口，不要用单次 iteration 判断趋势。
3. 若仍无法通过最终门槛，优先按终止原因分解 `frontier_termination_rate`（ground / tilt / position / cable）；再评估 yaw。先做只读诊断和固定 seed headless 评估，再改 reward、控制器或课程。
4. 只在生成 `model_accepted.pt` 后，运行 1--5 seed 的 `--suite all --strict` 独立评估。任何 seed 失败都不部署。
5. 通过 SITL 后才考虑 MAVROS/实机；部署 YAML 的默认倾角 guard 为 15°，小于训练的 25°，所以必须在该保守限制下重新验证。

## 7. 常用命令

```bash
# 全部单元测试（项目 Conda 环境没有 pytest，使用 unittest）
MPLCONFIGDIR=/tmp /home/bill/anaconda3/envs/flare/bin/python -m unittest discover -s tests

# 用现有 accepted 模型做严格评估；当前尚未生成 accepted 模型
MPLCONFIGDIR=/tmp /home/bill/anaconda3/envs/flare/bin/python \
  waypoint_passing_eval.py --log_dir logs/<run> --ckpt model_accepted.pt \
  --suite all --num-envs 256 --episodes 512 --seed 1 --strict \
  --output logs/<run>/evaluation_seed1.json

# 视觉检查某个 numeric checkpoint
MPLCONFIGDIR=/tmp /home/bill/anaconda3/envs/flare/bin/python \
  waypoint_passing_eval.py --log_dir logs/<run> --ckpt 2000 --device cuda:0
```

## 8. 本会话完成的代码清理与工作区注意事项

- 删除无引用的 `utils/mixer.py`；现有控制/混控在 `utils/px4_control.py`。
- 删除 `utils/config.py` 中无调用的历史 helper，删除环境中无调用的 `_sample_domain_range()`，清理两处未使用导入。
- 根目录新增 `.gitignore`，忽略 `logs/`、`__pycache__/`、Python bytecode 与 ruff cache；它**没有删除**任何当前日志或 checkpoint。
- 验证：`python -m unittest tests.test_training_management` 已通过 15 项，`git diff --check` 通过。
- 工作树本来就包含大量用户的未提交/未跟踪训练与实现改动。不要使用 `git reset`、`git checkout` 或批量删除来“清理”它。

## 9. 已知非阻塞问题

- `config/train/s1_train_config.yaml` 的新训练默认上限仍是 1600；当前已迁移 run 的目标是 2400，恢复命令必须显式传 `--max_iterations 2400`。
- 项目环境 `flare` 没有 `pytest`；测试标准为 `unittest`。
- 训练终态尚未验收；不要把 `model_best.pt` 或最后一个 `model_<n>.pt` 当作 deployment release。

更多面向使用者的说明见 `README.md`；部署细节见 `deployment/README.md`。
