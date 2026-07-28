# 项目状态

> 最后更新：2026-07-28

## 一、项目目标

训练并验证吊载四旋翼的 Genesis 强化学习 waypoint/yaw 跟踪策略，并以 PX4 姿态与推力接口通过 MAVROS 部署。

## 二、Skill清单

- `handoff` v1.1.0
- `simplify` v1.0.0

## 三、本次会话完成的工作

### 2026-07-28 工作摘要

- 清理无引用的 legacy mixer、无调用配置 helper 和未使用导入；新增运行产物忽略规则。
- 重写根目录 README，明确项目目标、训练/评估/部署边界与验收标准。
- 更新 AI 交接文档，记录当前最终宽泛化训练状态、恢复命令和风险项。

## 四、当前训练

- Run：`logs/s1_waypoint_passing_2026-07-27_23-29-09-804907`
- 阶段：`50:generalization_1.00`
- 目标：2400 PPO updates
- 状态：尚未产生 `model_accepted.pt`。

## 五、验证

- `python -m unittest tests.test_training_management`：15 项通过。
- `git diff --check`：通过。

## 六、已知待处理项

- 终态宽泛化的 frontier termination rate 和 yaw 尚未稳定达到 accepted gate。
- 在当前训练进程结束前，不要启动第二个 resume 进程。
- 只有 `model_accepted.pt` 经过多 seed 严格评估后才可进入部署流程。

## 七、文档入口

- 使用说明：`README.md`
- 下一位 AI：`AI_HANDOFF.md`
- 部署：`deployment/README.md`

## 八、git提交记录

- 本次会话未创建提交。
