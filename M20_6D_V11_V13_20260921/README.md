# M20 V11–V13 核心训练代码

保留 M20 训练/回放入口、奖励、观测、地形、PPO runner 和必要 USD 模型；已清理其他机器人、AMP、UI 示例、历史诊断文件和重复资源。

## 保留版本

共 14 个任务入口：

| 版本 | task ID |
|---|---|
| V11 | `M20-Stair-Continuous-Landing-V11-v0` |
| V11-FD | `M20-Stair-Flat-Descent-V11FD-v0` |
| V11.1 | `M20-Stair-V11.1-V11FD-RearPosture-v0` |
| V11 SoftAlt | `M20-Stair-SoftAlt-V11-v0` |
| V12 | `M20-Stair-V12-V9Teacher-6D-v0` |
| V13 | `M20-Stair-V13-V11FD-Alternation-v0` |
| V13 Critic6D | `M20-Stair-V13-V11FD-Alternation-Critic6D-v0` |
| V13 Critic12D | `M20-Stair-V13-V11FD-Alternation-Critic12D-v0` |
| V13.1 | `M20-Stair-V13.1-V11FD-OrderedAlternation-v0` |
| V13.1 Retention | `M20-Stair-V13.1-V11FD-OrderedAlternation-Retention-v0` |
| V13.2 | `M20-Stair-V13.2-V11FD-BarrierAlternation-v0` |
| V13.3 | `M20-Stair-V13.3-V11FD-FromScratch-v0` |
| V13.4 | `M20-Stair-V13.4-V11FD-PerceptiveFollow-v0` |
| V13.5 | `M20-Stair-V13.5-V11FD-NativeAlternation-v0` |

SoftAlt、Retention、V13.4 分别需要额外提供 `V11_SOFTALT_CHECKPOINT`、`V131_RETENTION_ACTOR_CHECKPOINT`、`V134_ASCENT_TEACHER_CHECKPOINT`。权重不在原包中。其余表内任务支持从零初始化。V13.5-RR 原包实现不完整，未保留注册。

`v10_unified_env_cfg.py`、`v10_unified.py`、`rough_env_cfg.py` 等是 V11–V13 的基础依赖，不能按版本号删除。

## 服务器运行

目标环境：Python 3.11、Isaac Sim 5.1.0、Isaac Lab 2.3.2、RSL-RL 5.0.1。先激活已配置好 Sim/Lab 的 Python 3.11 环境，在本目录执行：

```bash
python -m pip install -r requirements-training.txt
python -m pip check
python scripts/tools/check_source_bundle.py --hashes --runtime

# 真实仿真步进和 PPO 更新检查
python scripts/tools/test_m20_v135_runtime_smoke.py --headless --num_envs 16 --steps 8 --ppo_update --stage_restore_smoke

# 先跑 2 次迭代，确认日志和模型保存正常
python scripts/reinforcement_learning/rsl_rl/train.py --task M20-Stair-V13.5-V11FD-NativeAlternation-v0 --headless --device cuda:0 --num_envs 16 --max_iterations 2

# 短测试通过后开始正式训练，按显存调整 num_envs
python scripts/reinforcement_learning/rsl_rl/train.py --task M20-Stair-V13.5-V11FD-NativeAlternation-v0 --headless --device cuda:0 --num_envs 256 --max_iterations 30000 --seed 42 --run_name v135_from_scratch
```

切换版本时替换 `--task`。日志和权重输出到 `logs/rsl_rl/<experiment_name>/<run>/`。恢复训练追加 `--resume --load_run '<运行目录名>' --checkpoint model_1000.pt`。

回放示例：

```bash
python scripts/reinforcement_learning/rsl_rl/play.py --task M20-Stair-V13.5-V11FD-NativeAlternation-v0 --headless --num_envs 16 --checkpoint /absolute/path/to/model_1000.pt
```

必须保留整个目录并使用 editable 安装；模型按源码相对路径加载。M20 USD 为原始训练版本，5 个文件与原包内历史模型校验记录一致。许可证保留在根目录和模型目录。

清理后已通过内部模块引用检查、20 项 CPU 回归（包括合成观测上的 PPO 更新和 checkpoint 往返）。CPU 检查使用本地 RSL-RL 5.4.2 源码；目标 5.0.1、Isaac/PhysX 和 GPU 训练仍需在服务器验证。这里不包含 Sim/Lab/CUDA 或离线 Python 环境，依赖安装可能需要网络。本次未上传或启动服务器训练。
