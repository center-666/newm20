# M20：基于官方 URDF 的站立 MPC

详细公式推导和实现思路见 [离线 HTML 文档](docs/M20_MPC公式与实现说明.html) 或 [Markdown 源文档](docs/M20_MPC公式与实现说明.md)，包含模型、离散化、QP 推导、约束、力矩映射和当前限制。

这是可在 Windows CPU 上运行的 MuJoCo 仿真控制项目，不依赖 Isaac Sim、Isaac Lab 或 NVIDIA 显卡。已在本机完成无窗口物理仿真、外力扰动验证和离屏网格渲染。

当前范围：16 个关节、浮动基座、轮子主动制动、四点支撑下的机身站立和平衡控制。没有固定机身、焊接轮子或用位置执行器托住机器人。尚未实现轮式速度控制、接触切换、trot 步态或真机接口。

## 直接运行

在当前工作区的 PowerShell 中执行（独立 Python 环境和依赖已经安装）：

```powershell
cd C:\Users\zhongxin\shixidoc\DeepRobotics_M20\mpc
.\.venv\Scripts\python.exe run_mpc.py --viewer --seconds 30
```

也可以执行 `start_viewer.ps1`。窗口会在仿真结束后关闭；关闭窗口也可提前结束。首次使用建议直接运行上面的 Python 命令，以免 PowerShell 的脚本执行策略阻止 `.ps1`。

无窗口站立验证、扰动验证和模型测试：

```powershell
.\.venv\Scripts\python.exe run_mpc.py --seconds 30 --output results/standing_30s
.\.venv\Scripts\python.exe run_mpc.py --seconds 15 --push 30 --snapshot --output results/push_30N
.\.venv\Scripts\python.exe -m unittest -v test_mpc
```

`--push 30` 在仿真第 3.0～3.2 秒向机身施加世界坐标 +X 方向 30N 外力。`--snapshot` 需要 OpenGL，只影响最终截图，无窗口物理仿真不需要它。交互窗口启动入口已提供；本次自动验证覆盖的是离屏渲染，没有验证用户交互。

每次运行输出 `trajectory.csv`、`summary.json`、`standing.png`；截图另存 `m20_preview.png`。曲线中的足端力是 MPC 指令，不是接触传感器实测力。

## 模型来源

- 训练仓库：https://github.com/DeepRoboticsLab/rl_training
- 下载的训练提交：`9c0e710421b165a444b2c73e5a9d65ee3fafa299`
- 官方模型子模块：https://github.com/DeepRoboticsLab/deep_robotics_model
- 子模块固定提交：`119a332c544fe7cedc48d83754bbc20d8cddcf40`
- 实际读取：`../rl_training/deep_robotics_model/M20/urdf/M20.urdf`
- 原始模型许可证：`../rl_training/deep_robotics_model/LICENSE.txt`（BSD 3-Clause），原始文件和声明保留在子模块中。

`model.py` 直接解析这个 URDF，保留各连杆质量、完整惯量、关节轴与变换、关节限位、力矩上限、碰撞形状及 STL 外观。没有使用外部下载的参考 XML 代替 URDF；官方 MJCF 与 URDF 存在参数差异，因此本实现以 URDF 为准。URDF 总质量约 34.49144kg。

仿真场景另外加入地面和自由基座；关节增加数值阻尼与转子惯量（0.15、0.01），地面/机器人摩擦设为 0.8，并关闭机器人自身碰撞。轮子半径为 URDF 中的 0.09m。初始腿部角度参考训练仓库：前髋 -0.3rad、前膝 0.6rad，后腿相反。

## 控制结构

1. 用仿真真值获取姿态、全身质心、质心速度和机身角速度。
2. 在当前站姿下计算全身聚合惯量，采用小角度单刚体预测模型。
3. 每 20ms 求解一次 MPC，预测 12 步（0.24s），优化四个接触点的世界坐标三维力。
4. 约束法向力非负且不超过体重，采用线性摩擦约束 `|fx|, |fy| <= 0.5*fz`；该方形在仿真摩擦系数 0.8 的圆锥内。
5. 使用接触点雅可比，执行 `tau = qfrc_bias - J.T @ f + posture_PD`。负号对应地面对机器人的反力定义。轮子用关节角度/速度 PD 主动制动，不是运动学锁定。
6. 500Hz 更新底层力矩，按 URDF effort 限幅。MuJoCo 物理步长 2ms。

`centroidal_mpc.py` 是预测模型和 OSQP；`run_mpc.py` 是反馈、力矩控制、扰动、日志与绘图；`test_mpc.py` 验证重力平衡、摩擦约束、倾斜恢复力矩，以及 URDF 总质量和力矩上限。

## 本机验证结果

日期：2026-11-12；CPU：Intel Core Ultra 9 285H；Python 3.11.18；MuJoCo 4.0.1；OSQP 1.1.3。

| 验证 | 30 秒静止站立 | 15 秒仿真，30N 外力持续 0.2 秒 |
|---|---:|---:|
| 跌倒 / QP 失败 | 0 / 0 | 0 / 0 |
| QP 求解次数 | 1500 | 750 |
| 最大绝对 roll/pitch | 0.0056° | 0.209° |
| 最大质心高度误差 | 0.19mm | 1.06mm |
| 最大机身 XY 位移 | 1.56mm | 44.0mm |
| 平均 QP 构建及求解耗时 | 约 3.46ms | 约 3.46ms |

原始数据见 `results/standing_30s` 和 `results/push_30N`。计时是本次测量，站立测试的最慢一次约 23ms，超过 20ms 更新周期；Python 版本不保证硬实时。启动代码为小矩阵计算默认限制 BLAS 线程，避免线程开销。

## 当前限制与下一步

这里假设四个轮始终支撑，使用理想状态反馈和小角度模型；接触点采用轮心沿世界 Z 方向下移半径的近似，适用于接近平地直立的站姿。没有接触估计、轮式非完整约束、地形适应和在线全身惯量更新。QP 尚未纳入关节力矩/速度约束，而是在执行层限幅，因此不能保证所有工况下的动力学可行性。上述结果只说明所列仿真工况通过，不代表可以直接控制实机。

下一步可先加入目标高度/姿态命令与更广泛扰动测试，再实现轮式速度规划；抬腿行走需要额外加入步态调度、落脚点规划、摆腿轨迹和接触切换约束。

## 重建环境

如果删除了 `.venv`，在此目录执行：

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements-lock.txt
```

若重新下载官方仓库，需 `git clone --recurse-submodules https://github.com/DeepRoboticsLab/rl_training.git`，并保持 README 中所列提交，避免模型变化影响复现。
