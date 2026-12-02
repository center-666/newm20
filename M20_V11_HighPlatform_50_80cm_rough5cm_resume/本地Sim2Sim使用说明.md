# M20：Isaac Lab → MuJoCo 本地 sim2sim

> **2026-11-16 感知同步：** 按用户要求，新旧模型的本地回放均启用连续坡面过滤。旧V11仍按自身配置的高度范围提取楼梯，但连续斜坡不再输出台阶；这是对旧模型观测的部署修正，不代表旧模型重新训练过。新任务由保存配置中的`rl_training.v11_high_platform:perception`自动识别，使用训练项目同一份坡面/台沿提取代码、8–22cm楼梯和40/50/60/70/80cm单级高台6D。高台保持两帧确认、两步延迟；Actor仍63维。新任务场景为12区域，旧模型场景保留14区域，切换权重后面板自动更新。坡面没有台沿时6D应为零，6D不是坡度角传感器。

当前服务器高台训练的model15000已下载到`sim2sim_artifacts/model_v11_platform_15000/`。启动命令：`启动V11高台第15000轮Sim2Sim.cmd`。检查记录见`sim2sim_artifacts/latest_v11_platform_15000_6d_check.json`。这只是固定场景观测/推理检查，不能代表学会了翻越；40cm和80cm仍是TIME_LIMIT，需要继续观察新策略是否开始离地和净空。

新任务早期模型已下载到`sim2sim_artifacts/model_v11_platform_100/`，可用面板的“加载另一组checkpoint”选择；100轮仅用于接口验证，不代表已学会高台。旧V11 10000轮仍通过`启动V11_10000轮策略.cmd`启动。改变本地观测不会修改服务器训练。

已通过17项Sim2Sim检查，包括新旧V11在MuJoCo真实10/15/20/25/30°上下坡的坡脚、坡中、坡顶无台阶误报，真实8cm台阶检测、五档高台6D与新模型加载。过滤要求候选前后都有有效采样，刚进入扫描边界时可能稍后确认。训练奖励/课程只在训练环境中执行，Sim2Sim通过训练后的模型体现，不在回放时人为拉腿或抬身。

日期：2026-11-14。代码在当前项目内增量添加，没有复制整套训练工程。本地运行不需要安装 Isaac Sim 或 ROS2，不会停止、修改服务器训练。

## 多地形可视化工作台（优先使用）

现在可打开一个长期运行的MuJoCo窗口和中文控制面板，14个区域同时放在同一个场景中。要启动当前指定的10000轮策略，双击项目根目录 `启动V11_10000轮策略.cmd`；要查看上楼表现更好的1000轮对照，则使用 `启动V11最佳模型Sim2Sim.cmd`。工作台的3D渲染已提高到1600×900并使用高质量缩放。PowerShell入口可以显式指定权重目录：

```powershell
cd 'C:\Users\zhongxin\shixidoc\DeepRobotics_M20\M20_V11_HighPlatform_50_80cm_rough5cm_resume'
powershell -ExecutionPolicy Bypass -File .\打开MuJoCo多地形工作台.ps1 -Bundle .\sim2sim_artifacts\model_v11_1000_candidate
```

区域 1–7 为平地、±2.5 cm 块地、固定碎石、上/下坡、上/下楼；区域 8–14 为 50/55/60/65/70/75/80 cm 高台。块地峰谷差不超过 5 cm，碎石凸起不超过 5 cm；坡度可选10/15/20/25/30°；楼梯可在上楼/下楼间选择，高度8/10/12/14/16/18/20/22 cm、踏深25/30/35/40 cm，共32种组合。`[`/`]` 可循环切换全部区域。

- 初次打开是全场鸟瞰、机器人站立PD；不是自动让未成熟策略冲向高台。
- 下拉列表或MuJoCo窗口数字键1–9：重置到该区域起点，下楼/下坡会放到顶部正确高度。
- 点击“启用策略”或P，再调vx开始策略回放；W/S每次调整vx，A/D调yaw，X速度归零。
- 左上角实时显示原V11六维地形输入`[B1,H1,D1,B2,H2,D2]`，数值直接取本帧Actor输入；B表示边缘有效，H正负表示上/下台阶高度，D是带符号的前向距离。
- R重置当前区域，O全场鸟瞰，F跟随机器人，空格暂停；关闭任一窗口结束本次工作台。
- 面板修改楼梯高度/踏深/坡度后，点击“应用地形参数”，重建同一个场景窗口并回到站立模式；区域下拉框选择上楼、下楼或不同坡道类型。
- 可选择新的权重目录，不改代码；必须包含checkpoint.pt、env.yaml、agent.yaml。
- 翻倒会自动暂停并保留现场，按R重置；不会自动重置把失败掩盖掉。
- MuJoCo鼠标操作可旋转/缩放；控制面板显示区域、运行状态、速度命令和日志位置。

最佳V11 checkpoint 的来源、选择比较、实际楼梯回放记录和启动命令见[原始V11模型Sim2Sim记录](V11最佳模型Sim2Sim记录_20261116.md)。

当前Windows工作台使用MuJoCo真实渲染器嵌入Tk窗口，避开本机原生GLFW窗口白屏的问题；物理仿真仍由MuJoCo执行。场景窗口左键旋转、右键平移、滚轮缩放。原来单地形命令行程序的`--viewer`仍使用MuJoCo原生窗口，本机建议优先使用新的工作台入口。

画面现在默认最大化，并按窗口大小等比例放大；F11切换全屏，Esc退出全屏并将速度指令归零。快捷键在仿真窗口和控制面板都可用；焦点在速度/参数输入框时保留文本编辑。按P启用策略：W/S或↑/↓每次增减前向速度0.05m/s；A/D或←/→每次增减转向速度0.1rad/s；Q/E每次增减侧向速度0.05m/s。指令上限为前进±1.5m/s、侧移±0.5m/s、偏航±1rad/s。**松开按键保持设定速度，X归零，空格暂停仿真。**F跟随机器人、O鸟瞰、R重置，1–9切换区域，`[`/`]`切换全部14个区域。速度指令由策略尝试跟踪，并非直接设置机器人位置；早期模型可能无法准确后退、侧移或转向。

原始V11的三个本地权重包：`sim2sim_artifacts/model_v11_1000_candidate/`、`sim2sim_artifacts/model_v11_10000_candidate/`、`sim2sim_artifacts/model_v11_20000_candidate/`。控制面板点击“加载另一组 checkpoint”后选择相应目录，即可比较不同轮次；它们均为原始63维V11策略。当前默认模型及三者对照结论见[原始V11模型Sim2Sim记录](V11最佳模型Sim2Sim记录_20261116.md)。

![全部测试地形](sim2sim_artifacts/arena_preview.png)

工作台运行记录在 `sim2sim_artifacts/<时间>_workbench/`：`events.jsonl`记录加载、模式切换、重置、翻倒；`trajectory.jsonl`以10Hz记录状态、83维输入、16维动作和力矩摘要；`live_status.json`为当前状态；`scene_N.xml`为对应场景。这里新建的是运行记录，不是复制工程。

工作台可自由调整平移/转向命令，但已训练楼梯任务的核心仍是前向通过；侧走、掉头、高台下跳没有获得已验证的策略能力。地形相邻地带和跨区行走也不等于原Isaac课程分布，评估时优先从对应区域起点开始。

## 官方源码与后续sim2real接口

官方指定提交的M20 README、MuJoCo ROS2仿真节点、策略runner、基础runner和LICENSE已下载到 `sim2sim_artifacts/official_sdk_reference/`，`source_manifest.json`保存URL和SHA256。这是关键源文件参考集，不是完整可编译的ROS2仓库；Windows工作台参考其控制分层并适配当前83维策略。

新增 `scripts/tools/deployment_interface.py`，提供统一的 `RobotSample`、`ControlBackend`、`motor_targets` 和已接通的 `MuJoCoBackend`。观测/策略/关节目标转换与仿真执行分离，后续可以在不改网络接口的情况下增加SDK后端。

| 组件 | 当前本地 | 后续实机需要补齐 |
|---|---|---|
| 关节状态、IMU | MuJoCo读取并转训练坐标 | 官方SDK消息接入、时间戳、关节名称/符号/零点转换 |
| 21×15地形图 | MuJoCo射线 | 真实雷达/高程图，按机器人yaw对齐并处理缺测、延时 |
| 83维观测 | 共用当前桥接器 | 同一缩放、历史和前向命令门控；验证实机数据一致性 |
| 航向与阶段 | 仿真测试区域提供进入/退出范围 | 实际感知/状态估计实现，不能依赖仿真地形编号 |
| 策略 | checkpoint/TorchScript CPU推理 | 可增加ONNX/C++ runner；官方57维runner需改为83维 |
| 控制目标 | 训练关节顺序→MuJoCo motor | SDK的硬件关节方向/offset只在SDK边界变换一次 |
| 实机执行 | 未实现，没有网络发送 | SDK连接、陈旧状态处理、命令超时、限幅、模式切换和实际电机增益标定 |

本次交付是可视化sim2sim和可复用的软件接口；没有宣称实机已连接或已完成sim2real。共享接口也不代表USD/MJCF/实机动力学已标定一致。

## 1. 已搭建内容和实际验证结果

- 主程序：`scripts/tools/sim2sim_m20.py`。
- 策略与观测适配：`scripts/tools/sim2sim_bridge.py`。
- TorchScript导出：`scripts/tools/export_sim2sim_actor.py`。
- Windows启动入口：`运行Sim2Sim.ps1`。
- 测试：`tests/test_sim2sim.py`。
- 本地依赖：复用 `../teacher_single_policy/.verify-venv/Scripts/python.exe`，已安装PyTorch 2.7.1 CPU、MuJoCo 4.0.1、NumPy、PyYAML。
- 权重样本：`sim2sim_artifacts/model_200/`，包含真实服务器第200轮checkpoint、该轮env.yaml/agent.yaml、来源和SHA256、导出的83维Actor。
- 模型：复用 `../rl_training/deep_robotics_model/M20/mjcf/M20.xml` 和同目录meshes，不修改官方模型文件。

实际检查：默认姿态PD站立3秒，机身稳定在约0.554m，无MuJoCo数值警告；第200轮策略平地10秒前进约1.14m；粗糙地形10秒回放完成；上楼约3.8秒侧翻；下楼10秒未达到配置出口。真实模型还很早期，**代码运行通过不等于策略已学会上下楼，也不等于已达到sim2real标准**。

服务器原始RSL-RL 5.0.1 `MLPModel`与本地Actor在同一组16×83输入上的输出一致性检查通过，最大绝对误差约7.63e-6。TorchScript导出与重载也做了数值比对。六项本地测试覆盖关节排列、力矩方向、重力方向、轮角屏蔽、上下楼射线几何、原始历史/延时、实际checkpoint回放及服务器输出对照。

## 2. 如何打开和运行

Windows PowerShell切换到项目目录：

```powershell
cd 'C:\Users\zhongxin\shixidoc\DeepRobotics_M20\M20_V11_HighPlatform_50_80cm_rough5cm_resume'

# 首先检查站立；会打开MuJoCo窗口
powershell -ExecutionPolicy Bypass -File .\运行Sim2Sim.ps1 -Stand -Seconds 10

# 当前样本策略在平地回放，默认显示窗口
powershell -ExecutionPolicy Bypass -File .\运行Sim2Sim.ps1 -Terrain flat -Vx 0.2 -Seconds 30

# 8cm台阶、30cm踏深上楼/下楼
powershell -ExecutionPolicy Bypass -File .\运行Sim2Sim.ps1 -Terrain stairs-up -Height 0.08 -Depth 0.30 -Vx 0.2 -Seconds 20
powershell -ExecutionPolicy Bypass -File .\运行Sim2Sim.ps1 -Terrain stairs-down -Height 0.08 -Depth 0.30 -Vx 0.2 -Seconds 20

# 固定块状起伏路面，不是松散可移动碎石
powershell -ExecutionPolicy Bypass -File .\运行Sim2Sim.ps1 -Terrain rough -Seconds 20

# 不打开窗口，快速检查
powershell -ExecutionPolicy Bypass -File .\运行Sim2Sim.ps1 -Terrain flat -Seconds 10 -Headless
```

关闭窗口可结束回放；检测明显翻倒也会结束当前回放并记录FALL。此程序没有发送机器人控制指令、连接真实机器人或ROS话题的功能。没有自动重置掩盖失败的逻辑。

主程序更多选项：

```powershell
$py = '..\teacher_single_policy\.verify-venv\Scripts\python.exe'
& $py .\scripts\tools\sim2sim_m20.py --help
& $py .\scripts\tools\sim2sim_m20.py --terrain flat --vx 0.2 --vy 0.1 --yaw-rate 0.1 --seconds 10 --noise
& $py .\tests\test_sim2sim.py
```

默认使用干净观测（保留原有特征确认与延时），`--noise`启用训练对应噪声，强度按当前适配器阶段2配置。上下楼当前只支持直线vx测试，拒绝侧移/转向命令，避免假称已复现复杂路线。

## 3. 与官方 sdk_deploy 的关系

参考仓库：https://github.com/DeepRoboticsLab/sdk_deploy

本次检查固定提交：`20279073bc43522aa06b0abf611bb2daaa53d87d`。

参考文件：

- `src/M20_sdk_deploy/README.md`：ROS2策略节点和MuJoCo节点的工作方式。
- `src/M20_sdk_deploy/run_policy/m20_policy_runner.hpp`：57维标准观测、关节顺序、缩放与默认角度。
- `src/M20_sdk_deploy/interface/robot/simulation/mujoco_simulation_ros2.py`：力矩PD、IMU/关节数据与模型接口。

官方默认Actor是57维，这个项目是83维，所以没有直接把官方policy.onnx拿来替换训练策略。官方SDK链路有硬件关节符号/零点变换；本程序直接使用训练关节坐标和MJCF同名关节，不再重复套用SDK的 `JOINT_DIR/POS_OFFSET`。应避免重复翻转一次。

本地采用单进程Python闭环，省去Windows上ROS2/C++编译与DDS通信配置；以后若要迁移官方ROS2部署链路，需要将本程序的83维观测与历史状态同样实现到部署端。

## 4. 策略输入和关节映射

| 输入片段 | 索引（从0开始） | 内容 |
|---|---|---|
| 角速度 | 0–2 | 机身坐标角速度，scale=0.25 |
| 重力 | 3–5 | 世界向下单位向量变换到机身坐标 |
| 速度指令 | 6–8 | vx、vy、yaw-rate，使用训练的加速度限幅 |
| 关节位置 | 9–24 | 16关节相对默认角度，轮位置置0 |
| 关节速度 | 25–40 | 16关节速度，scale=0.05 |
| 上次动作 | 41–56 | 上次经wrapper裁剪的16维动作 |
| 当前台阶特征 | 57–62 | 两个边缘的[b,H,D]，来自实际MuJoCo射线 |
| 历史台阶特征 | 63–80 | 0.1/0.2/0.3秒前的三帧6维特征 |
| 航向误差 | 81–82 | 相关攀爬阶段的sin/cos航向误差，其余阶段为0 |

策略顺序为FL三腿关节、FR三腿关节、HL三腿关节、HR三腿关节，然后FL/FR/HL/HR四轮。MJCF顺序是每腿四关节穿插，本代码通过名称获取qpos/qvel/actuator下标，没有假设两者顺序相同。

感知使用315条向下射线，21×15网格、10cm间隔、扫描中心前移0.35m。射线只打到地面/台阶，不打机器人。复用当前项目 `Elevation6D` 和原始 `extract_three_risers_points` 的纯Torch函数；保留符号高度、两帧确认、两帧迟滞、两控制步延时、0.1/0.2/0.3秒历史。没有凭地形名称手填台阶高度给Actor。

为避免导入Isaac，几何提取器仅从现有源码中编译两个纯Torch函数，方式与项目已有CPU感知对齐测试相同。修改原始感知源码会影响本地回放，需要重新运行测试。

## 5. 控制参数来自这次训练快照

| 项目 | 数值 |
|---|---|
| Actor | 83→512→256→128→16，ELU，确定性均值 |
| 物理周期 / 策略周期 | 0.005s / 0.02s，4个物理步执行一次策略 |
| 默认前腿hipy/knee | −0.3 / +0.6 rad |
| 默认后腿hipy/knee | +0.3 / −0.6 rad |
| hipx动作缩放 | 0.125 |
| hipy、knee动作缩放 | 0.25 |
| 轮速动作缩放 | 5.0 |
| 腿PD | Kp=80、Kd=2 |
| 轮速PD | Kp=0、Kd=0.6 |
| 腿/轮力矩上限 | 76.4 / 21.6 N·m |
| 原始动作裁剪 | **±100**，按本轮agent.yaml读取，不是其他项目的±5 |
| 目标位置/速度裁剪 | 按env.yaml的action term裁剪，当前均±100 |
| 延时 | 默认1个物理步（5ms），`--delay 0`可对照；训练中每回合0或1步随机 |

每个物理步计算PD力矩并裁剪，再按名称映射给MuJoCo motor。自碰撞关闭，与当前训练的对应开关一致。

## 6. 更换后续checkpoint

把**同一次训练**的下面三个文件放在一个权重目录中：

```text
checkpoint.pt     # 复制目标model_N.pt并改名，原件保留
env.yaml          # 该运行params/env.yaml
agent.yaml        # 该运行params/agent.yaml
```

运行：

```powershell
powershell -ExecutionPolicy Bypass -File .\运行Sim2Sim.ps1 -Bundle 'D:\data\m20_model_3000' -Terrain flat -Seconds 20
```

只允许受支持的ELU、83维输入/16维动作、无Actor归一化的RSL-RL checkpoint，遇到其他架构、观测顺序或归一化会报错，不会偷偷裁剪维度继续跑。

导出可独立推理的TorchScript：

```powershell
$py = '..\teacher_single_policy\.verify-venv\Scripts\python.exe'
& $py .\scripts\tools\export_sim2sim_actor.py --bundle 'D:\data\m20_model_3000' --output 'D:\data\m20_model_3000\actor_83d.pt'
```

TorchScript只包含网络；仍需要正确的83维观测和动作控制接口。默认样本已经导出 `sim2sim_artifacts/model_200/actor_83d.pt`。主回放程序直接加载checkpoint，不依赖导出文件。

## 7. 日志、图像与验证边界

每次运行自动创建一个独立结果目录（不是新的代码工程）：

- `scene.xml`：实际MuJoCo场景，保留绝对mesh路径。
- `metadata.json`：模型/checkpoint SHA256、关节映射、网络、噪声、延时、控制周期。
- `trajectory.csv`：位置、速度、力矩峰值、饱和计数、翻倒状态。
- `policy_io.npz`：完整83维输入与网络原始16维输出。
- `result.json`：运行时间、数值警告、翻倒及路线出口标记。

上下楼的 `route_exit_reached` 只是通过配置路线出口且未翻倒，不等于Isaac训练中的干净逐级完成率。旧首次检查结果里的 `terrain_passed` 也是同类简化标记，不能拿来与训练成功率直接比较。

场景预览：

![本地MuJoCo M20与楼梯](sim2sim_artifacts/preview_stairs.png)

尚未宣称完全一致的部分：

- 训练用USD、本地用官方MJCF；质量惯性与碰撞网格尚未逐项做USD↔MJCF认证。
- MuJoCo与PhysX接触求解不同；没有复现PhysX的关节速度硬限幅。
- 默认评估采用名义质量/摩擦等，不自动复制训练中的全部域随机化。
- 当前是直线平地/固定块状路面/直线楼梯测试场景，不是训练用的金字塔地形分布。
- 航向特征用测试路线的进入/退出区间启停，并未在MuJoCo复现完整Isaac课程/后轮平台确认状态机。
- 当前只验证CPU推理与本地物理回放，不支持本程序直接驱动真实机器人。

这些差异会影响性能，所以应先在平地检验符号/速度/姿态，再检查8cm上下楼，逐步增加高度，并保留各轮日志。
