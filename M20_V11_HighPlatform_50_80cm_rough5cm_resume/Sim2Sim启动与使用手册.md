# M20 本地 Sim2Sim 启动与使用手册

适用项目：`DeepRobotics_M20/M20_V11_HighPlatform_50_80cm_rough5cm_resume`  
平台：Windows PowerShell、MuJoCo、PyTorch CPU。本文介绍如何启动本地 Isaac Lab 策略到 MuJoCo 的闭环仿真、切换权重、测试各类地形并查看结果。**所有命令都在 PowerShell 中执行；先进入项目根目录。**

```powershell
cd 'C:\Users\zhongxin\shixidoc\DeepRobotics_M20\M20_V11_HighPlatform_50_80cm_rough5cm_resume'
```

本地仿真不会连接或控制真实机器狗，也不需要启动 Isaac Sim、ROS 2 或服务器训练。当前物理模型使用项目旁边的官方 M20 MJCF；策略推理使用本机 CPU。

## 1. 首次启动前检查

```powershell
$py = '..\teacher_single_policy\.verify-venv\Scripts\python.exe'
Test-Path $py
& $py --version
& $py -c "import torch, mujoco, numpy, yaml; print('torch', torch.__version__); print('mujoco', mujoco.__version__)"
Test-Path '..\rl_training\deep_robotics_model\M20\mjcf\M20.xml'
Test-Path '.\sim2sim_artifacts\model_v11_1000_candidate\checkpoint.pt'
```

前三个路径检查应返回 `True`，并打印 Python、PyTorch 和 MuJoCo 版本。如果 Python 环境缺失，不要另建一个不带依赖的环境；先看项目目录中的 `requirements-sim2sim.txt` 和原使用说明。

## 2. 推荐启动方式：多地形可视化工作台

工作台把 14 个测试区域放在同一个 MuJoCo 场景里，可以手动选起点、启用策略、调整命令和参数。建议从 PowerShell 启动，这样启动错误会显示在终端：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\打开MuJoCo多地形工作台.ps1
```

也可以双击项目根目录的 `打开MuJoCo.cmd`，但它使用无控制台的 Python 窗口，报错不容易查看。想指定权重时：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\打开MuJoCo多地形工作台.ps1 `
  -Bundle '.\sim2sim_artifacts\model_v11_1000_candidate'
```

工作台默认加载本地的 `model_v11_1000_candidate`（第 1000 轮原生 V11 策略）。也可以点击面板里的“加载另一组 checkpoint + env.yaml + agent.yaml”切换权重。

### 工作台操作顺序

1. 等 MuJoCo 场景窗口和中文控制面板都打开；第一次启动时机器狗站在区域起点，策略处于关闭状态。
2. 在控制面板下拉框选择地形区域。也可以先点击场景窗口，再用数字键 `1`–`9` 选择前九区，或按 `[` / `]` 在全部 14 区循环。
3. 按 `R` 将机器狗重置到所选区域的起点；下坡和下楼会从顶部正确高度开始。
4. 点击场景窗口让它获得键盘焦点，再按 `P` 启用策略。
5. 用 `W/S` 或 `↑/↓` 调前进速度；`A/D` 或 `←/→` 调转向；`Q/E` 调侧移；`X` 将速度命令归零；空格暂停/继续。
6. 按 `F` 跟随机器狗，`O` 查看全场，`F11` 切换全屏。翻倒会暂停并保留现场；按 `R` 才会重置。

速度键每按一次调整一个小步长，松开后会保持设定速度。需要停止时按 `X`，不要把暂停键当作速度归零。工作台的 14 个区域是同一仿真世界中的独立测试起点；不要从一个区域直接走到邻区来替代单地形测试。

### 工作台地形参数

面板可配置楼梯高度 `8/10/12/14/16/19/22 cm`、踏深 `25/30/35/40 cm` 和坡度 `5/10/15/20/25°`。修改后点击“应用地形参数并重置场景”。块状起伏的高度为 ±2.5 cm（峰谷差不超过 5 cm）；固定碎石高度不超过 5 cm；高台区域为 `50/55/60/65/70/75/80 cm`。高台只是可测试的地形，不代表当前策略已经学会攀登。

## 3. 单地形命令行回放

`运行Sim2Sim.ps1` 会自动选择项目的 Python 环境和 MuJoCo 模型。默认加载旧的示例权重 `model_200`；测试当前 V11 时要显式传入 `-Bundle`。

### 先检查站立 PD

这是零动作 PD 稳定性检查，不会运行学习策略：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\运行Sim2Sim.ps1 -Stand -Seconds 10
```

预期会打开 MuJoCo 窗口，机器狗保持站立。若此步骤报错，先不要判断策略能力，先排查环境、MJCF 和依赖。

### 运行当前 V11 策略

```powershell
$bundle = '.\sim2sim_artifacts\model_v11_1000_candidate'

# 平地，前进 0.2 m/s，最多仿真 20 秒
powershell -NoProfile -ExecutionPolicy Bypass -File .\运行Sim2Sim.ps1 `
  -Bundle $bundle -Terrain flat -Vx 0.2 -Seconds 20

# ±2.5 cm 固定块状起伏
powershell -NoProfile -ExecutionPolicy Bypass -File .\运行Sim2Sim.ps1 `
  -Bundle $bundle -Terrain rough -Vx 0.2 -Seconds 20

# 8 cm 高、30 cm 踏深的上楼和下楼
powershell -NoProfile -ExecutionPolicy Bypass -File .\运行Sim2Sim.ps1 `
  -Bundle $bundle -Terrain stairs-up -Height 0.08 -Depth 0.30 -Vx 0.2 -Seconds 20
powershell -NoProfile -ExecutionPolicy Bypass -File .\运行Sim2Sim.ps1 `
  -Bundle $bundle -Terrain stairs-down -Height 0.08 -Depth 0.30 -Vx 0.2 -Seconds 20
```

`-Height` 和 `-Depth` 的单位是米：`0.08` 表示 8 cm，`0.30` 表示 30 cm。命令行单地形程序可选 `flat`、`rough`、`stairs-up`、`stairs-down`；坡道、固定碎石和七档高台可在多地形工作台或第 5 节的 14 区批量评估程序中测试。

只做快速无窗口回放：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\运行Sim2Sim.ps1 `
  -Bundle $bundle -Terrain flat -Vx 0.2 -Seconds 10 -Headless
```

无窗口回放结束只表示仿真运行结束；要判断是否走完整条路线，应看批量评估结果中的 `outcome`，不要仅凭进程正常退出判断通过。

## 4. 高级参数与直接调用 Python

启动脚本没有暴露的参数，可以直接传给主程序：

```powershell
$py = '..\teacher_single_policy\.verify-venv\Scripts\python.exe'
& $py .\scripts\tools\sim2sim_m20.py --help
```

常用参数：

| 参数 | 含义 | 示例 |
|---|---|---|
| `--bundle` | 含策略文件的目录 | `--bundle .\sim2sim_artifacts\model_v11_1000_candidate` |
| `--model` | M20 MJCF 文件 | `--model ..\rl_training\deep_robotics_model\M20\mjcf\M20.xml` |
| `--terrain` | `flat/rough/stairs-up/stairs-down` | `--terrain stairs-up` |
| `--height`、`--depth` | 楼梯高度、踏深，单位米 | `--height 0.08 --depth 0.30` |
| `--stairs` | 楼梯级数 | `--stairs 6` |
| `--seconds` | 最大仿真秒数 | `--seconds 20` |
| `--vx`、`--vy`、`--yaw-rate` | 前进、侧移速度和转向角速度命令 | `--vx 0.2 --vy 0 --yaw-rate 0` |
| `--delay` | 执行器延迟物理步数，仅支持 0 或 1 | `--delay 0` |
| `--noise` | 打开适配的观测噪声 | `--noise` |
| `--viewer` | 打开 MuJoCo 窗口 | `--viewer` |
| `--stand` | 使用零动作 PD，不加载策略 | `--stand` |
| `--seed` | 场景随机种子 | `--seed 123` |
| `--output` | 指定本次结果目录 | `--output .\sim2sim_artifacts\my_run` |

例如，打开 MuJoCo 窗口，在粗糙块地用噪声回放当前 V11：

```powershell
& $py .\scripts\tools\sim2sim_m20.py `
  --bundle .\sim2sim_artifacts\model_v11_1000_candidate `
  --terrain rough --vx 0.2 --seconds 20 --noise --viewer
```

楼梯主程序目前只接受直线 `vx` 测试；`stairs-up/down` 配合非零 `--vy` 或 `--yaw-rate` 会报参数错误。若在命令中指定了 `--output`，目标目录必须尚不存在，否则程序会停止，避免覆盖旧记录。

## 5. 对全部地形做批量策略评估

批量评估依次从 14 个区域各自的起点启动策略，适合做可重复的地形回归。当前严格判据是：普通地形走到配置路线出口；高台则要求四个轮子都实际接触台面、位于台面范围内，并持续支撑 0.4 秒。

```powershell
$py = '..\teacher_single_policy\.verify-venv\Scripts\python.exe'
& $py .\scripts\tools\evaluate_sim2sim_terrain.py `
  --bundle .\sim2sim_artifacts\model_v11_1000_candidate `
  --model ..\rl_training\deep_robotics_model\M20\mjcf\M20.xml `
  --seconds 30 --vx 0.4 `
  --output .\sim2sim_artifacts\my_v11_terrain_eval.json
```

加 `--noise` 可测试带观测噪声的情况。脚本一次评估完整的 14 个区域，最大运行时间取决于每区秒数。结果 JSON 中重点查看：

- `passed` / `total`：按路线出口或高台严格支撑条件通过的区域数。
- `stations[].outcome`：`ROUTE_EXIT`、`PLATFORM_ALL_WHEELS_SUPPORTED_0.4S` 或 `TIME_LIMIT` / `FALL`。
- `simulated_s`、`final_position`、`max_x`：仿真时间和运动结果。
- `all_wheels_supported_max_s`：四轮同时支撑高台的最长时间。
- `saturated_control_steps`、`mujoco_warning_counts`：执行器饱和和仿真数值告警。

`ROUTE_EXIT` 是固定仿真路线上的结果，不等同于 Isaac Lab 训练成功率。评估采用固定场景参数；单次通过也不代表随机种子、噪声、不同速度或实机都能通过。当前第 1000 轮 V11 的复核结果为 7/14：平地、块状地、固定碎石、10°坡和 8 cm 上下楼样例通过；50–80 cm 七档高台均未达到严格支撑判据。详见[地形验证记录](本地Sim2Sim模型地形验证_20261115.md)。

## 6. 更换训练权重

每个权重包必须由**同一次训练运行**导出这三个匹配文件：

```text
checkpoint.pt    # 目标 model_N.pt 的副本，重命名为 checkpoint.pt
env.yaml         # 同一运行目录下的 params/env.yaml
agent.yaml       # 同一运行目录下的 params/agent.yaml
```

不要把不同训练运行的 checkpoint、env 和 agent 混放；不要覆盖或改名原始训练文件。将三份副本放在一个新目录，例如 `D:\data\m20_model_3000`，然后检查：

```powershell
Get-ChildItem 'D:\data\m20_model_3000'
Test-Path 'D:\data\m20_model_3000\checkpoint.pt'
Test-Path 'D:\data\m20_model_3000\env.yaml'
Test-Path 'D:\data\m20_model_3000\agent.yaml'
```

把新权重用于工作台：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\打开MuJoCo多地形工作台.ps1 `
  -Bundle 'D:\data\m20_model_3000'
```

用于单地形：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\运行Sim2Sim.ps1 `
  -Bundle 'D:\data\m20_model_3000' -Terrain flat -Vx 0.2 -Seconds 20
```

脚本会检查网络结构、观测维度及配置是否匹配；不支持的架构会报错停止。当前默认配置需与策略的观测、动作定义一致。`model_200` 是 83 维 OnePolicy 样例，`model_v11_1000_candidate` 是 63 维原生 V11；它们不能互换配置文件。

可选：导出 TorchScript 以便后续部署侧集成。该文件只包含网络，仍需实现相同的观测与动作接口：

```powershell
& $py .\scripts\tools\export_sim2sim_actor.py `
  --bundle 'D:\data\m20_model_3000' `
  --output 'D:\data\m20_model_3000\actor.pt'
```

## 7. 查看日志和验证代码

单次命令行回放默认在 `sim2sim_artifacts` 下新建带时间戳的目录，包括 `scene.xml`、`metadata.json`、`trajectory.csv`、`policy_io.npz` 和 `result.json`。工作台则每次新建 `*_workbench` 目录，主要文件是 `events.jsonl`、`trajectory.jsonl`、`live_status.json` 和 `scene_N.xml`。这些是运行记录，不是模型文件。

查看最近生成的结果：

```powershell
Get-ChildItem .\sim2sim_artifacts -Directory |
  Sort-Object LastWriteTime -Descending |
  Select-Object -First 10 Name,LastWriteTime

# 把这里替换为本次运行目录
Get-Content '.\sim2sim_artifacts\<本次运行目录>\result.json'
Import-Csv '.\sim2sim_artifacts\<本次运行目录>\trajectory.csv' |
  Select-Object -Last 10
```

运行代码回归测试：

```powershell
$py = '..\teacher_single_policy\.verify-venv\Scripts\python.exe'
& $py -m pytest .\tests\test_sim2sim.py -q
```

## 8. 常见问题

- **提示找不到 Python**：确认先 `cd` 到项目根目录，并检查 `..\teacher_single_policy\.verify-venv\Scripts\python.exe` 是否存在。
- **提示找不到 checkpoint 或 YAML**：确认 `-Bundle` 指向包含三个匹配文件的目录，且权重和 YAML 来自同一训练运行。
- **MuJoCo 找不到 mesh**：使用项目提供的 MJCF 路径，不要单独移动 `M20.xml` 或它旁边的 `meshes` 文件夹。
- **窗口打开但机器狗不动**：工作台初始是站立 PD；在面板或场景窗口按 `P` 才启用策略，再给非零速度命令。
- **键盘没有反应**：先点击 MuJoCo 场景窗口获取焦点；面板控件获得焦点时，按键可能输入到控件里。
- **机器狗翻倒**：工作台会暂停保留现场；记录地形、参数、权重和日志目录，再按 `R` 重置进行下一次测试。
- **命令显示 `TIME_LIMIT`**：表示时间内没有满足路线出口/高台支撑判据；查看逐区位置、速度和 trajectory，不要据此判断仿真接口未启动。
- **楼梯命令不接受侧移/转向**：当前楼梯验证器只支持直线前进命令，这是代码的明确限制。

## 9. 验证边界

本地 Sim2Sim 是 MuJoCo 中运行策略的闭环仿真，用于检查观测、策略推理、动作映射和地形通过情况。训练用 Isaac/USD 与本地 MJCF 的惯性、碰撞、接触求解还没有做完整等价认证；MuJoCo 通过也不等于 PhysX、sim2real 或实机安全认证。本项目当前没有向真实机器人发送控制指令的代码。

更多策略结构、83 维观测组成、关节映射、模型差异和 sim2real 接口说明见[本地 Sim2Sim 技术说明](本地Sim2Sim使用说明.md)。
