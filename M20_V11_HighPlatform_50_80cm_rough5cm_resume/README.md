# M20 OnePolicy：V11楼梯与单级30–70 cm高台

> **2026-11-16 折扣因子对照：** 当前共享任务 `gamma` 从0.995恢复为原始V11的0.99；8192环境、seed=42，从零重新训练30000轮，不加载旧checkpoint。命令、奖励、地形、课程和512→256→128网络保持本次修改前设置。旧模型和日志保留；新日志后缀为 `onepolicy_gamma099_fresh`。下方0.995为历史配置。操作与核验记录见 `sim2sim_artifacts/gamma099_restart.json`。

> **最新四项修复（2026-11-15，第12节覆盖下方旧配置）：** 奖励侧上楼/下楼状态机按真实地形组隔离，Actor仍63D；楼梯每个有效物理落阶（含首阶）立即支付1分，交替另加0.5，到顶5分，真实失败扣5，均按事件dt归一化。顺序偏好不终止；真实立面碰撞与跨级分开记录。下楼前支撑确认后保留旧世界台沿等待后腿，最多4秒。楼梯0.8→1.2→1.5 m/s由本方向、步高、踏深的64个有效速度尝试解锁，包含真实过滤命令曝光，低速/旧档样本不帮助晋级；不再由高台或全局阶段直接提速。131项CPU测试通过，源码校验通过；尚未部署到服务器或完成新配置GPU训练。详见[对照文档第12节](楼梯训练与原始V11对照_20261114.md)。

> **服务器V11只读诊断（2026-11-15）：** 已解析原始任务截至10434轮的TensorBoard快照，发现连续交替落脚、净空结算与完整下阶奖励全程为0，上楼定向出生列与实际地形列错位，且同名碰撞终止包含步态违规。完整数据、统计口径、代码复现、曲线和当前OnePolicy改进建议见[服务器训练拆解报告](V11服务器训练拆解与OnePolicy改进建议_20261115.md)。这次诊断未停止或修改服务器训练，也未将报告中的候选方案写入训练代码。

> **当前修订（2026-11-15，第11节，覆盖下方历史值）：** 普通地形目标速度分阶段扩大至vx±2、vy±1 m/s、wz±2 rad/s；坡地最终±1.2/±0.5/±1，楼梯前进0.2–0.8→1.2→1.5 m/s。16 cm上楼质量门槛最近64回合≥65%后，只开放30 cm单级高台，随后按本高度64回合成功率依次解锁40/50/60/70 cm，禁止低台回放替高台过关。高台阶段占比10%→15%→20%；个人2胜升/3败降只统计本难度，跳过重复高度行。中间奖励预算9、最终成功12；未成功时收回阶段奖一半，并另扣5；gamma=0.995。Actor63/Critic611、512→256→128及初始航向保持保留。120项CPU测试通过；完整审核、门槛及未验证风险见[对照文档第11节](楼梯训练与原始V11对照_20261114.md)。未上传或修改服务器任务，未证明高台策略已训练成功。

> **2026-11-15 复核补充：** 原V11保存配置为5–23 cm连续楼梯、30 cm踏深、8×8 m地块，当前离散楼梯与8×6 m地块还改变了连续阶数；并非整套训练完全对齐。已修复交替落脚掩码广播错误、下楼航向目标reset错误，104项CPU回归通过。高台放松的是pitch与矢状面动作，roll、关节软限位−5、机身接触终止仍保留。详细逐项表与待验证问题见《楼梯训练与原始V11对照_20261114.md》第8节。本次未修改服务器运行任务。

> **2026-11-15 当前训练配置（覆盖下方历史说明）：** Actor为63D（57+当前6D）、无地形帧堆叠，网络512→256→128；Critic611D，额外43D高台上下文。楼梯、命令及高台规则的更新见对照文档第10节。

> **多地形可视化入口：本次指定的10000轮策略双击 `启动V11_10000轮策略.cmd`。** M20从平地起步，场景显示Actor实际接收的V11 6D输入，包含平地、粗糙、碎石、坡道、楼梯和50–80 cm高台。控制面板可切地形、调参数和速度；键盘在仿真窗口与面板中都可操作。楼梯有32种高度/踏深组合，坡度可选10–30°，速度上限vx±1.5、vy±0.5 m/s、yaw±1 rad/s。使用方法见[本地Sim2Sim使用说明](本地Sim2Sim使用说明.md)和[模型对比记录](V11最佳模型Sim2Sim记录_20261116.md)。

> **本地 sim2sim：** 工作台同屏展示 14 个区域，支持原生 V11 63D 和旧 OnePolicy 83D checkpoint；新OnePolicy也为63D，但使用自身6D生成和偏航命令保持，需要随本任务新训练模型验证。键盘控制和按区域复位可用。当前模型回放结果与局限见[本地 Sim2Sim 地形验证](本地Sim2Sim模型地形验证_20261115.md)。

> **2026-11-14 当前修订：** Actor/Critic 为 512→256→128，8192 环境从零训练30000轮；取消两轮无支撑60ms硬终止，立面碰撞改用PhysX逐接触点法向力。首腿抬起/净空/跨越/落台统计、目标锁定、上下楼与原始V11的差异、验证边界见 [楼梯训练与原始V11对照](楼梯训练与原始V11对照_20261114.md)。下方历史描述中的“扩大MLP”和旧终止规则以本次修订为准。

> **高台奖励信用分配：** 双前腿抬升1.5分→净空跨沿1.5分→持续前支撑3分→双后腿抬升1.5分→净空跨沿1.5分→四轮稳定成功12分。阶段奖单回合最多9分；失败/超时收回其一半并另扣5分。允许短暂卸载和提前后腿蹬起，不套用楼梯交替步态。第7节描述阶段物理条件，第11节覆盖最新奖励结算和课程。

> 当前共享任务保留八阶段课程；楼梯 8–22 cm 范围按原始 V11 地形生成器训练。高台比例仍按原有阶段计划开放；课程门槛、命令阶段和覆盖范围见《训练设置审阅报告.md》。

> 下面保留的独立任务命令和旧50–80 cm sim2sim工作台说明属于对照/历史用途；不代表当前共享任务的地形或新策略已具备的能力。本次本地修订没有更改服务器正在运行的训练。

独立 Python 包：`m20_v11`；基于原 V11 的机器人模型、感知和 PPO。本项目把**高台**作为独立地形类别，其奖励和重置与楼梯等地形区分；共享策略任务在一次训练中采样这些不同类别。独立高台对照任务从低处正面接近垂直台壁，爬上台面，四轮稳定支撑后结束回合，不包含 80 cm 下台或跳落训练。

## 任务入口

| task ID | 用途 |
|---|---|
| `M20-OnePolicy-V11-History-v0` | 单级30–70 cm高台和V11多地形共享策略，Actor63维，Critic611维 |
| `M20-MultiTerrain-V11-Guarded-v0` | 楼梯和其他 V11 地形的独立对照，不含高台 |
| `M20-HighPlatform-V11-v0` | 独立高台对照，默认高度30/40/50/60/70 cm；奖励仍是独立配置 |
| `M20-HighPlatform-50cm-V11-v0` | 固定 50 cm，调试/评估 |
| `M20-HighPlatform-80cm-V11-v0` | 固定 80 cm，调试/评估 |
| `M20-HighPlatform-V11-Baseline-v0` | 独立的原 V11 多地形基线对照；保留它自己的地形与奖励配置，不混入高台训练 |

与旧项目的包名和 task ID 独立，避免装到同一环境时覆盖原 `rl_training`。共享 V11 依赖中的辅助函数继续保留。

## 独立高台对照任务的具体设置

- Isaac Lab terrain generator 只注册 `high_platform` 一种子地形；每个训练列都是该类别的一整段高台面。单块地形 8 × 6 m，入口垂直面位于局部 `x=3.0 m`，抬高后的连续平面从这里延伸到 `x=7.5 m`，长 4.5 m、宽 6 m，高度为 50–80 cm。没有楼梯、碎石、崎岖面、坡地、隐藏斜坡或用小台阶拼出的“总高度”。
- 重置在低地，机身距台面前缘约 1.15–1.35 m，朝向 +X。高度课程序列从 0.50 m 开始，最高严格为 0.80 m。
- 连续成功两回合提升一档，连续失败三回合降低一档；到 80 cm 后保持最高档，不使用到顶后随机换级的行为。
- **V11 的 6D 感知形式和 actor observation 函数保持原样**：`[B1,H1,D1,B2,H2,D2]`。复用 riser 特征仅作为台沿几何编码，不把地形归类为楼梯；高台台沿写入第一组三项，第二组没有后续边缘时为空。支撑相位和接触真值不进入 6D。把台沿最大可检测高度设为 0.85 m，使 0.50–0.80 m 高度落入检测范围。仍使用 21 × 15 射线网格、63 维 actor 输入、16 维动作。
- 高台训练不启用 V11 多级楼梯专用地形 ID、楼梯命令门控或楼梯进度/交替落脚奖励；高台使用自己的前后腿阶段奖励与成功判定。V11 通用机器人模型、动作接口和感知 ABI 继续复用。
- 当前训练目标是从低地爬上这段连续高台面并稳定站住：四轮中心位于台面内部、轮底高度接近实际台面、各轮有向上支撑力，机身保持姿态和离地间隙、速度较低，持续 0.4 秒后回合结束。腾空、只有前轮登台、地面绕行或机身碰撞不计成功；当前不训练沿台面持续行走或从另一端下台。
- 动作奖励采用高台专属的三段过程状态（只用于仿真侧奖励、门控和日志，不加入 actor observation）：**后轮支撑占比不超过 50% 时无前轮抬升进度奖励，50%–55% 线性增加，达到 55% 后全额；两只前轮在台面稳定支撑至少 0.06 秒后，才开放后轮抬升奖励；四轮持续稳定 0.4 秒才算完成**。前支撑丢失和前支撑建立前后轮抢先抬升会受罚，不叠加楼梯逐级进度或交替抬腿奖励。
- 前轮抬升、前支撑、后轮抬升各自使用有界单调进度/一次性事件奖励；没有成功则终止的 episode 处罚。奖励按控制步长归一化，来回摆动不能重复累计同一份进度。
- 保留原 M20 USD、执行器、关节限制、V11 MLP 和 observation 维度。高台任务使用固定低速前进命令、无转向、关闭推力随机化、低恢复系数，以及按前后支撑阶段切换的奖励；放宽高台上允许的机身俯仰范围和膝部活动区。**未擅自提高电机力矩/转速或改硬件模型**。机身碰撞、侧翻、越界仍终止。
- 关闭爬升期间的随机推力，采用较低前进命令 0.15–0.35 m/s 和较小接触回弹，便于先验证基本任务。
- 新任务使用本地简单材质和无 HDR 贴图的灯光，减少首次加载时的远程材质依赖。

## 主要文件

| 文件 | 内容 |
|---|---|
| `source/m20_v11/m20_v11/high_platform_geometry.py` | 原生 trimesh 高台与高度映射 |
| `high_platform_terrain.py`（同上目录） | Isaac 地形配置适配 |
| `high_platform_core.py` | 支撑判定、进度预算、课程更新的纯张量逻辑 |
| `high_platform_mdp.py` | 环境状态、重置、奖励、终止、课程 |
| `high_platform_env_cfg.py` | 高台环境与固定 50/80 cm 变体 |
| `high_platform_ppo_cfg.py` | V11 PPO 配置及独立日志目录 |
| `scripts/reinforcement_learning/rsl_rl/train.py` | Python 训练入口 |
| `scripts/reinforcement_learning/rsl_rl/play.py` | 模型回放 |
| `scripts/tools/smoke_high_platform.py` | 服务器实际 Isaac/PhysX/PPO 短测 |
| `tests/` | 本地 CPU 回归 |

高度修改应通过配置中的 `HighPlatformTaskCfg.height_levels` 完成；地形行数与此序列必须一致。当前校验只接受 0.50–0.80 m。不要只用 Hydra 改高度字段而保留旧生成的地形。

## 服务器安装与短测

目标环境沿用已讨论的 Python 3.11、Isaac Sim 5.1.0、Isaac Lab 2.3.2、RSL-RL 5.0.1。先激活已经能使用 Sim/Lab 的 Python 3.11 环境，再进入本项目根目录：

```bash
python -m pip install -r requirements-training.txt
python -m pip check
python scripts/tools/check_source_bundle.py --hashes --runtime

# 检查所有新地形/判定的 CPU 逻辑
python tests/test_high_platform.py

# 真实 Isaac 仿真步进、有限性与 PPO 更新；必须在服务器执行
python scripts/tools/smoke_high_platform.py --headless --num_envs 16 --steps 16 --ppo_update

# 单独验证最高台面的加载和运行
python scripts/tools/smoke_high_platform.py --task M20-HighPlatform-80cm-V11-v0 --headless --num_envs 16 --steps 16 --ppo_update

# 完整训练入口的 2 次迭代短测，验证日志/checkpoint
python scripts/reinforcement_learning/rsl_rl/train.py --task M20-HighPlatform-V11-v0 --headless --device cuda:0 --num_envs 16 --max_iterations 2 --seed 42 --run_name smoke
```

短测通过后再开始正式训练：

```bash
python scripts/reinforcement_learning/rsl_rl/train.py --task M20-HighPlatform-V11-v0 --headless --device cuda:0 --num_envs 256 --max_iterations 30000 --seed 42 --run_name high_platform_50_80cm
```

256 是保守起始并行数，需按实际显存调整；没有宣称达到任何训练速度或成功率。日志输出在 `logs/rsl_rl/m20_v11_high_platform_50_80cm/`，模型为其中各运行目录的 `model_*.pt`。

回放同一策略在固定高度的表现：

```bash
python scripts/reinforcement_learning/rsl_rl/play.py --task M20-HighPlatform-50cm-V11-v0 --headless --num_envs 16 --checkpoint /absolute/path/to/model.pt
python scripts/reinforcement_learning/rsl_rl/play.py --task M20-HighPlatform-80cm-V11-v0 --headless --num_envs 16 --checkpoint /absolute/path/to/model.pt
```

继续本项目训练可追加 `--resume --load_run '<运行目录名>' --checkpoint model_1000.pt`。不要假定任意历史 checkpoint 都与本项目兼容。

## 已验证与限制

本地已通过 17 项 CPU 地形/支撑/课程/状态回归，包括原 V11 射线转换与检测函数识别 0.50、0.80 m；另单独验证了 V11 6D actor 观测函数和核心 V11 感知代码未改变，rear-braced front-lift 奖励需后轮承重、后轮抬升奖励必须等待前轮支撑。还完成了合成观测上的真实 PPO 参数更新和 checkpoint 往返一致性检查。源文件语法、任务注册、内部引用和 M20 USD 完整性已检查。

CPU 检查使用 Python 3.11.18、PyTorch 2.7.1+cpu；PPO 检查使用本地 RSL-RL 5.4.2 源码。目标 5.0.1 的实际执行、Isaac/PhysX、GPU 训练尚未验证，不能用 CPU 结果替代服务器短测。

**代码已实现连续高台面地形、V11 原样 6D 感知及前后肢分段奖励，但没有训练出或验证能爬上 50–80 cm 的策略。** 代码不命令某个关节按手写轨迹动作；PPO 从 V11 的全身关节动作中学习后腿蓄力、前腿上台支撑、后腿跟进，并以四轮在台面稳定支撑作为本任务终点。能否从零学会以及实机可行性仍需服务器仿真、逐阶段评估和安全审查。没有修改机器人硬件参数来保证“爬得上”，也没有把腾空或越过边缘算作成功。

本项目没有包含 Sim/Lab/CUDA 环境或预训练权重，安装 Python 依赖可能需要联网。整个目录应一起上传，使用 editable 安装以保留相对模型路径。本次未连接服务器或启动长时间训练。


## 多地形保护任务

`M20-MultiTerrain-V11-Guarded-v0` 为楼梯、粗糙地面、箱块和坡地的独立对照任务，不包含高台；共享任务 `M20-OnePolicy-V11-History-v0` 在此基础上加入高台及其地形专属设置。楼梯允许并步或交替，不固定左右先后；楼梯目标有效及前向命令时，两个或以上轮失支撑持续 0.06 秒终止。接触力为近似判断，门控限制和实际行为需仿真验证。

```bash
python tests/test_multi_terrain_guard.py
python scripts/reinforcement_learning/rsl_rl/train.py --task M20-MultiTerrain-V11-Guarded-v0 --headless --device cuda:0 --num_envs 16 --max_iterations 2 --seed 42 --run_name smoke
```

## 共享 onepolicy

高程图和6D提取已重新按原始调用链核对，具体见原《训练设置审阅报告》第13节。地图工具、旧中值剖面检测器和V11点坐标6D路径分别说明；共享actor恢复原版“确认/滞回→2%概率保持→H/D有符号加性噪声→2步6D延迟”的顺序，保留高程图/H/D标准差1/1/2 cm并按阶段增强。按原形式取消自加的±3σ噪声截断；物理范围限幅和B无效位清零保留。高程归一化与采样保持有独立配置，双线性平移默认关闭，避免与V11点提取器不匹配。奖励/成功判定/critic仍用干净几何；坡面伪边缘和实机效果尚需验证。

同一 actor 输入为原 63 维加过去 0.10、0.20、0.30 秒的 6 维地形观测和 2 维楼梯航向误差，共 83 维；历史在每个环境重置时独立清空，初始化以当前观测填充。动作仍为 16 维。actor 和 critic 隐藏层均为 `[512, 256, 128]`，原 63 维 checkpoint 不能直接用于本任务。高台、楼梯和其他地形在一次训练中采样，按地形标签区分高台奖励、重置、课程、终止及扰动，标签不作为 actor 输入。地形混合不等于已经构建连续跨地形路线。

Actor 的最后两维为关键攀爬阶段目标航向误差的 sin/cos。楼梯、高台接近阶段允许有限的转向/平移命令；临近入口后锁定攀爬模式，前向速度继续随机变化，目标侧向与偏航速度为零。所有发布命令统一限制加速度，actor 和奖励读取同一命令。高台允许成对抬升，楼梯多腿失支撑终止不作用于高台。高台不再叠加平地恢复和下降专属奖励。细节以修订后的原审核报告为准；本次重新生成 reviewed 包，旧 heading 压缩包仍不是当前版本。

```bash
python tests/test_one_policy.py
python tests/test_one_policy_heading.py
python tests/test_one_policy_curriculum.py
python tests/test_one_policy_commands.py
python tests/test_one_policy_perception.py
python tests/test_one_policy_runner_cpu.py
python scripts/tools/check_source_bundle.py --hashes --runtime
python scripts/reinforcement_learning/rsl_rl/train.py --task M20-OnePolicy-V11-History-v0 --headless --device cuda:0 --num_envs 16 --max_iterations 2 --seed 42 --run_name smoke_onepolicy
python scripts/reinforcement_learning/rsl_rl/train.py --task M20-OnePolicy-V11-History-v0 --headless --device cuda:0 --num_envs 256 --max_iterations 30000 --seed 42 --run_name onepolicy
```

本地完成 CPU 合成 PPO 与 checkpoint 测试，未启动 Isaac/PhysX 或 GPU 训练；应先完成服务器短测再启动长训练。扩展观测和网络不保证消除梯度冲突或形成期望的动作。

## 本次部署入口与验证状态

2026-11-14 复核版通过75项本地CPU回归（68项训练/感知逻辑、7项部署保护），另通过83维合成PPO更新与checkpoint往返。修复部分环境重置导致其他环境重复积分航向、重复推进楼梯保护计时的问题，并补回课程对继承正则强度的同步。仍未完成目标RSL-RL5.0.1/Isaac/PhysX实测。

在原Windows工作区运行已更新的 `upload_onepolicy_heading.ps1`，默认选择最新 `M20_V11_OnePolicy_reviewed_日期_时间.zip`。脚本使用SSH交互口令，不储存密码；新建独立发布目录，在既有Docker中先验证运行时、CPU测试、全地形GPU短测和2轮生产配置，再以256环境/30000轮启动共享任务。详见原《训练设置审阅报告》第14节。

GPU短测单独入口为：

```bash
python scripts/tools/smoke_one_policy.py --headless --device cuda:0 --num_envs 20 --steps 32 --output /absolute/path/to/new_smoke_directory
```

该短测会覆盖20列、行0/4/6，并执行一次PPO更新及checkpoint重载；只是执行有效性测试，不是攀爬能力验证。服务器执行流程会记录状态，任何检查失败即停止后续训练，不覆盖旧项目、不终止其他GPU任务。当前工具环境SSH在认证前被拒绝，故本轮**尚未上传或启动服务器训练**。部署脚本的真实Docker运行也仍待执行，不能把本地校验通过等同于已开训。

## 2026-11-14 粗糙地形续训配置

续训副本把 45 cm 箱块单元的最大相对起伏限制为 ±5 cm；增加 16 cm 网格碎石地形，单元起伏为 ±2.5 cm；粗糙组包含箱块和碎石，替代原来的 `random_rough` 高度场。粗糙地形采样的线速度/姿态、关节姿势和动作变化软惩罚按原函数值减半；关节硬限位、碰撞和终止条件保持原强度。粗糙组课程通过率从 60% 调至 50%。

TensorBoard 的 `Curriculum/terrain_levels` 下新增每种地形类型的当前环境数/采样占比、最近 64 个已结束回合的通过率、速度跟踪分数、超时率、各终止项率、地形等级、加权回合总回报和主要奖励项贡献；同时记录当前课程阶段、每条晋级门槛的样本数和要求通过率。可以用 `type_boxes_*`、`type_gravel_*`、`type_pyramid_stairs_inv_depth25_*` 等标签区分具体类型，`gate_rough_*`、`gate_stairs08_*` 等标签显示卡在哪一阶段/门槛。

`type_..._success_rate` 对平地/箱块/碎石/坡地表示“超时正常结束、无其他终止且速度跟踪分数≥0.50”的最近窗口比例；上楼细分类型按有效台阶确认且无保护违规统计；下楼类型按至少完成两级下降且未违规统计；高台按四轮支撑成功状态统计。`type_..._tracking_score` 为 `0.7*线速度分 + 0.3*偏航分`；超时、各具体终止项、回合长度、总回报和列出的主要奖励项另行记录。采样占比按当前 4096 个环境的地形类型统计；阶段晋级率使用最近至多 64 个已结束的对应组回合，样本门槛和通过率阈值由 `gate_..._required_*` 明确给出。

2026-11-14 服务器端检查：原训练在第 3986 轮处已停止，最后保存点为 `model_3900.pt`。新配置经过旧部署流程中的运行时检查、9 组 CPU 测试、20 环境/全部 terrain columns 的 GPU 短测，以及两轮 checkpoint resume 短测后，从 `model_3900.pt` 续训额外 30000 轮；正式训练迭代上限显示为 `33900`。新日志位于原训练根的 `.../m20_one_policy_terrain_history/<timestamp>_onepolicy_rough5cm_resume/`，TensorBoard 自动读取该目录。实测在第 3923 轮附近晋级到阶段 2；后续当前门槛是坡地至少 60% 和 8–10 cm 楼梯至少 55%。这是训练有效性与课程状态记录，不代表策略已具备对应地形能力。

新续训载入旧 `model_3900.pt`，追加训练 30000 轮，训练总轮次会从 3900 继续到 33900；旧源码、日志和检查点保留。通过部署脚本传入：

```bash
python scripts/tools/server_training.py deploy --job /mnt/afs2/zxmulu/isaac/onepolicy_jobs/<new-job> --archive /mnt/afs2/zxmulu/isaac/onepolicy_jobs/<new-job>/<release>.zip --sha256 <archive-sha256> --num-envs 4096 --iterations 30000 --resume-run /mnt/afs2/zxmulu/isaac/onepolicy_jobs/onepolicy_4096_20261114_rectfix_v3/training/logs/rsl_rl/m20_one_policy_terrain_history/2026-11-14_05-14-04_onepolicy_reviewed --resume-checkpoint model_3900.pt
```
