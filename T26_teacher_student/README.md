# M20 T26 教师—学生代码整理

下载日期：2026-11-13。来源：[center-666/arcus-shixi-project](https://github.com/center-666/arcus-shixi-project)。
分支 `main`，固定提交 `52e31e26302bdf24cce884c0f4f7e75b7c6aa82f`（提交日期 2026-09-28）。

本目录对应历史 **T26 Nonstep Gate / Teacher17200 Hybrid PPO** 主线。

- 训练阶段参数：`real_clutter_t26_teacher17200`。
- 注册任务：`PerceptiveMoEStudentTerrainHybridRealClutterT26-Deeprobotics-M20-v0`。
- 教师：`teacher24/model_17200.pt`；代表学生：T26 `model_9800.pt`。
- Actor 输入 `57 + 5 × 402 = 2067` 维，输出 `16` 维动作；雷达地形编码、MoE 和 command-conditioned lift gate 接入动作路径。
- `t26_self_refine.py` / `docs/M20_T26_SELF_REFINE.md` 是后续不加载在线教师的 Stage-3 探索，阅读历史教师—学生 T26 时应从下面列出的 Hybrid PPO 入口开始。

## 目录

| 位置 | 内容 |
|---|---|
| [repository/m20/m20_rl_training2/](repository/m20/m20_rl_training2/) | 完整训练项目：source、scripts、docs、tests，以及仓库收录的 M20 USD |
| [repository/m20/m20_sdk_deploy/](repository/m20/m20_sdk_deploy/) | 完整配套部署源码：雷达观测桥、ONNX runner、sim2sim、M20 MJCF |
| [repository/m20/t23_t27_interview_dossier/](repository/m20/t23_t27_interview_dossier/) | 原仓库的 T23–T27 架构、演进、阅读快照和证据资料 |
| [repository/m20/](repository/m20/) | 原始 M20 总体设计、训练/部署说明、kunyu_ppo 等上下文资料 |
| [repository/rsl_rl/](repository/rsl_rl/) | 同一仓库收录的 RSL-RL 算法库源码 |
| [T26_代码索引.md](T26_代码索引.md) | 按训练、算法、环境、观测、部署分类的权威源码入口 |
| [文件清单.csv](文件清单.csv) | 全部 M20 和 RSL-RL 文件的路径、大小、Git blob SHA-1 与本地 SHA-256 |
| [下载来源与校验.json](下载来源与校验.json) | 固定提交、范围、文件统计、校验结果、缺失训练输入 |

保留原始目录布局，`m20_rl_training2` 和 `m20_sdk_deploy` 的相邻关系与上游一致。训练源码未修改；说明和清单保存在仓库外。

## 下载范围与校验

使用 Git partial clone + sparse checkout，已实际下载当前提交中 **m20 全目录 5075 个文件**和 **rsl_rl 全目录 105 个文件**，合计 **5180 个文件、100.04 MiB**（Git 中原始文件大小，不含 `.git`）。
逐文件比对 GitHub tree 的 Git blob SHA-1，Windows CRLF 转换文件按 LF 归一化校验；全部通过，未发现 Git LFS 指针占位文件。仓库工作区干净。
Git 保留 4 个提交的历史和目录元数据；无关项目与历史版本的文件内容仍按需联网下载。本目录不是整个大型 monorepo 的离线全量镜像。

## 继续训练前需要补齐的文件

GitHub 当前完整 tree 中未收录下面四份文件，因此本次下载不包含这些二进制产物；它们不是漏下载，也无法通过本仓库 `git lfs pull` 找回。

| 文件 | 原项目要求的位置（相对于本目录） |
|---|---|
| T26 学生 checkpoint | `repository/m20/m20_rl_training2/logs/rsl_rl/deeprobotics_m20_perceptive_student_hybrid_corridor_nonstep_teacher17200_t26/2026-08-23_11-25-31_corridor_nonstep_gate_t26_from12000_seed45/model_9800.pt` |
| Teacher17200 checkpoint | `repository/m20/m20_rl_training2/logs/rsl_rl/teacher24/model_17200.pt` |
| 真实雷达回放 | `repository/m20/m20_sdk_deploy/lidar_captures/m20_real_clutter_flat_20260820.npz` |
| 仿真雷达回放 | `repository/m20/m20_sdk_deploy/lidar_captures/m20_sim_flat_noisy_20260820.npz` |

部署台账记录了 `policy_student_corridor_nonstep_teacher17200_t26_model9800_deploy2067.onnx`，但该 ONNX 产物也未收录于 GitHub tree。台账见 [m20_policy_models.tsv](repository/m20/m20_sdk_deploy/src/M20_sdk_deploy/scripts/m20_policy_models.tsv)。需要从原训练/板端机器另行取回权重、回放和导出产物。

训练依赖匹配项目的 Isaac Sim / Isaac Lab、PyTorch/CUDA 及 Python 环境；原脚本默认路径为 Linux 的 `/home/ubuntu/...`。本次完成源码下载、分类和完整性核对，未安装训练环境，也未执行训练、仿真或真机部署。仓库中的少量 USD 文件已随代码下载；实际运行前仍应检查 USD 引用的外部资产是否齐全。

## 原训练入口

补齐上述四份文件并配置好 Isaac Lab 环境后，在 Linux/WSL 的 `repository/m20/m20_rl_training2` 目录使用下列入口；路径和环境需按实际机器填写：

```bash
PYTHON_BIN=/实际的IsaacLab环境/bin/python \
TEACHER_CHECKPOINT_PATH=/实际的权重目录/model_17200.pt \
NUM_ENVS=256 \
MAX_ITERATIONS=30000 \
bash scripts/run_m20_stair_v23.sh real_clutter_t26_teacher17200
```

原入口从 `model_9800.pt` 做 `--weights_only_start` 初始化，不恢复旧 optimizer；默认 seed 45。这里的 256 个环境仅为资源配置示例，原脚本默认 8192，需按显存调整。继续其他父模型时可设置 `REALCLUTTER_SOURCE_EXPERIMENT`、`REALCLUTTER_SOURCE_RUN`、`REALCLUTTER_SOURCE_CKPT`，避免误选 T27/T28/T29。

## 建议阅读顺序

先看 [T23–T27 演进说明](repository/m20/t23_t27_interview_dossier/LINEAGE.md)，然后按 [T26 代码索引](T26_代码索引.md) 阅读训练入口、task 注册、HybridTerrainPPO、terrain encoder、T26 env/runner；最后看雷达观测桥与部署 runner。

原仓库 `t23_t27_interview_dossier/code/` 是阅读快照；开发、训练以 `m20_rl_training2/source` 和 `m20_sdk_deploy/src` 中的源码为准。
