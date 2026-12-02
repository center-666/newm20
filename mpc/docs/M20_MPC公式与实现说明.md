# M20 站立 MPC：公式推导与实现说明

版本日期：2026-11-12。本文对应本目录上一级的 `model.py`、`centroidal_mpc.py`、`run_mpc.py`，描述已经实现的控制器，另行标注尚未实现的功能。

## 1. 设计目标与整体思路

第一个目标是让 M20 在平地、四轮保持支撑且主动制动的条件下，维持初始质心位置与水平姿态，并抵抗小幅外力扰动。当前没有抬腿步态，也没有轮式行驶命令。

控制思路是：先根据当前状态预测“如果给四个接触点不同的力，接下来机身会怎样运动”，再寻找一组能让未来状态接近目标、同时满足接触约束的力。随后把第一步接触力映射为电机力矩，执行后再次获取状态并重新优化。

```text
官方 URDF → MuJoCo 完整机器人模型 → 当前状态
                                      ↓
初始站立目标 → 简化刚体预测 → 接触力优化（50 Hz）
                                      ↓
                  雅可比映射 + 动力学补偿 + 关节 PD
                                      ↓
                            电机力矩更新（500 Hz）
                                      ↓
                              MuJoCo 物理积分
```

这里有两个不同的模型：

| 模型 | 用途 | 自由度或维数 |
|---|---|---|
| MuJoCo 多刚体模型 | 模拟腿、轮、机身和地面接触 | 6 个浮动基座速度自由度 + 16 个关节速度自由度 |
| MPC 单刚体模型 | 快速预测整体质心和机身姿态运动 | 12 维状态，12 维控制输入 |

MuJoCo 的广义位置向量为 23 维（基座位置 3、四元数 4、关节角 16）；广义速度为 22 维。MPC 的 12 维状态并不包含每个关节角。控制器同时使用 MPC 和 PD，当前测试没有进行移除 MPC 或移除 PD 的消融对比，因此不能把全部稳定效果单独归因于 MPC。

## 2. 坐标系、符号与输入输出

采用世界坐标系 W，Z 轴朝上；B 表示机身坐标系。所有 MPC 接触力、质心位置、线速度和角速度均用世界坐标表达。力的定义统一为“地面对机器人施加的力”。

| 符号 | 含义 | 维数 / 单位 |
|---|---|---|
| η | 机身 roll、pitch、yaw | 3 / rad |
| p | 全身质心位置 | 3 / m |
| ω | 机身角速度，世界坐标表达 | 3 / rad·s⁻¹ |
| v | 全身质心速度 | 3 / m·s⁻¹ |
| fᵢ | 第 i 个轮地接触点的地面反力 | 3 / N |
| cᵢ | 第 i 个接触点位置 | 3 / m |
| rᵢ = cᵢ − p | 质心到接触点的力臂 | 3 / m |
| m | URDF 全部连杆的总质量 | kg |
| I_W | 关于全身质心的聚合转动惯量近似 | 3×3 / kg·m² |
| qⱼ、τ | 16 个驱动关节的角度与力矩 | 16 / rad、N·m |

状态按代码中的固定顺序排列：

$$
x=\begin{bmatrix}\eta\\p\\\omega\\v\end{bmatrix}
=\begin{bmatrix}
\phi&\theta&\psi&p_x&p_y&p_z&\omega_x&\omega_y&\omega_z&v_x&v_y&v_z
\end{bmatrix}^{T}\in\mathbb{R}^{12}.
$$

MPC 的输入按左前、右前、左后、右后排列：

$$
u=\begin{bmatrix}f_{fl}\\f_{fr}\\f_{hl}\\f_{hr}\end{bmatrix}\in\mathbb{R}^{12},
\qquad f_i=\begin{bmatrix}F_{xi}\\F_{yi}\\F_{zi}\end{bmatrix}.
$$

求解器输入包括当前状态 x、目标状态、四个力臂和惯量；输出为第一步的 4×3 接触力矩阵。机器人执行层接收的是 16 维关节力矩，二者不是同一种输入。

## 3. 从 URDF 获得质量、惯量与接触几何

### 3.1 总质量和质心

对所有连杆求和：

$$
m=\sum_{j=1}^{n_b}m_j,\qquad
p=\frac{1}{m}\sum_{j=1}^{n_b}m_jp_j.
$$

当前 URDF 得到总质量约 34.49143983 kg。质心反馈由 MuJoCo 的 `subtree_com` 获取，包含所有腿部和轮子质量，不只是机身连杆。

### 3.2 聚合惯量

首先把各连杆自身质心处的惯量旋转到世界坐标，再利用平行轴定理移到全身质心：

$$
I_0=\sum_j\left[R_jI_jR_j^T+
m_j\left((d_j^Td_j)I_3-d_jd_j^T\right)\right],
\qquad d_j=p_j-p.
$$

代码在初始站姿下计算一次 I₀，之后用当前机身旋转矩阵近似更新：

$$
I_W(t)\approx R_{WB}(t)I_0R_{WB}(t)^T.
$$

这里初始机身朝向是单位旋转，所以初始世界惯量可以作为机身参考惯量使用。如果以后允许非零初始朝向，应先转换为机身参考坐标。腿的运动会改变真实聚合惯量，当前没有在线重算这一变化。

### 3.3 接触点近似

轮半径来自 URDF，为 0.09 m。用轮心沿世界竖直方向向下移动一个半径近似接触位置：

$$
c_i\approx p_{wheel,i}-0.09e_z,\qquad r_i=c_i-p.
$$

每次 MPC 更新重新计算力臂，但在本次预测的 12 步内将它们冻结。这个近似适合平地、接近直立的制动轮站立；倾斜车轮、坡面及滚动接触需要更精确的接触几何。

## 4. 连续动力学：为什么接触力能够控制机身

### 4.1 平移动力学

对整个机器人应用牛顿第二定律：

$$
\dot p=v,\qquad m\dot v=\sum_{i=1}^{4}f_i+mg,
\qquad g=\begin{bmatrix}0\\0\\-9.81\end{bmatrix}.
$$

因此四个支撑力的合力决定质心加速度。竖直合力等于体重且其他条件平衡时，质心可以维持高度；水平合力可以改变水平速度。

### 4.2 转动动力学

刚体在世界坐标下的转动关系为：

$$
I_W\dot\omega+\omega\times(I_W\omega)
=\sum_{i=1}^{4}r_i\times f_i.
$$

当前预测模型忽略陀螺耦合项，并近似为：

$$
\dot\omega\approx I_W^{-1}\sum_{i=1}^{4}[r_i]_\times f_i.
$$

叉乘矩阵定义为：

$$
[r]_\times=\begin{bmatrix}
0&-r_z&r_y\\r_z&0&-r_x\\-r_y&r_x&0
\end{bmatrix},\qquad [r]_\times f=r\times f.
$$

力臂使不同轮子的支撑力产生不同力矩。对横滚或俯仰的恢复，既可能通过竖直力差实现，也可能通过水平力及其力臂实现，由优化器共同分配。

### 4.3 姿态运动学近似

实际欧拉角变化率与角速度之间有依赖姿态的变换。当前站立目标接近零姿态，代码采用：

$$
\dot\eta\approx\omega.
$$

该式仅在接近初始水平朝向时适用，不能作为大角度转向或翻滚的精确运动学。还忽略了腿部相对运动产生的额外角动量，所以这是一种单刚体近似，而非完整全身质心动力学模型。

## 5. 离散化：得到 A、B 和重力项

在一个预测时间步内，冻结接触位置和惯量，并假设接触力不变。记步长 Δt = 0.02 s，得到：

$$
\eta_{k+1}=\eta_k+\Delta t\omega_k+
\frac{\Delta t^2}{2}I_W^{-1}\sum_i[r_i]_\times f_{i,k},
$$

$$
p_{k+1}=p_k+\Delta t v_k+
\frac{\Delta t^2}{2}\left(\frac{1}{m}\sum_i f_{i,k}+g\right),
$$

$$
\omega_{k+1}=\omega_k+\Delta t I_W^{-1}\sum_i[r_i]_\times f_{i,k},
$$

$$
v_{k+1}=v_k+\Delta t\left(\frac{1}{m}\sum_i f_{i,k}+g\right).
$$

由于保留了位置与角度的二阶项，这不是单纯的前向欧拉更新，而是对冻结后的双积分模型采用分段恒定输入积分。

整理成仿射离散模型：

$$
x_{k+1}=Ax_k+Bu_k+d,
$$

$$
A=\begin{bmatrix}
I_3&0&\Delta t I_3&0\\
0&I_3&0&\Delta t I_3\\
0&0&I_3&0\\
0&0&0&I_3
\end{bmatrix}\in\mathbb{R}^{12\times12},
$$

$$
B_i=\begin{bmatrix}
\frac{\Delta t^2}{2}I_W^{-1}[r_i]_\times\\
\frac{\Delta t^2}{2m}I_3\\
\Delta t I_W^{-1}[r_i]_\times\\
\frac{\Delta t}{m}I_3
\end{bmatrix}\in\mathbb{R}^{12\times3},
\qquad B=\begin{bmatrix}B_{fl}&B_{fr}&B_{hl}&B_{hr}\end{bmatrix},
$$

$$
d=\begin{bmatrix}0_3\\\frac{\Delta t^2}{2}g\\0_3\\\Delta t g\end{bmatrix}.
$$

A 在当前设计中为常量；B 随每次求解时的力臂和惯量而更新，在单次预测区间内固定。

## 6. 多步预测与决策变量

预测步数 N = 12，总预测时长 0.24 s。将未来的控制输入堆叠：

$$
U=\begin{bmatrix}u_0\\u_1\\\vdots\\u_{N-1}\end{bmatrix}\in\mathbb{R}^{144},
\qquad
X=\begin{bmatrix}x_1\\x_2\\\vdots\\x_N\end{bmatrix}\in\mathbb{R}^{144}.
$$

例如前两步为：

$$
x_1=Ax_0+Bu_0+d,
$$

$$
x_2=A^2x_0+ABu_0+Bu_1+Ad+d.
$$

整体可写为：

$$
X=\mathcal{A}x_0+\mathcal{B}U+\mathcal{D}=SU+b,
$$

$$
\mathcal{A}=\begin{bmatrix}A\\A^2\\\vdots\\A^N\end{bmatrix},
\quad
S=\mathcal{B}=\begin{bmatrix}
B&0&\cdots&0\\
AB&B&\cdots&0\\
\vdots&\vdots&\ddots&\vdots\\
A^{N-1}B&A^{N-2}B&\cdots&B
\end{bmatrix}.
$$

其中第 k 个偏置块为：

$$
b_k=A^kx_0+\sum_{j=0}^{k-1}A^jd,\qquad k=1,\ldots,N.
$$

代码通过循环递推构造 S 和 b，没有显式创建全部 A 的幂。状态已经由输入消元，所以优化变量只有 U，而不是同时优化 X 和 U。

## 7. 目标函数：未来状态误差与支撑力正则化

### 7.1 参考状态

初始质心位置记为 p₀，参考状态为：

$$
x_{ref}=\begin{bmatrix}0_3\\p_0\\0_3\\0_3\end{bmatrix}.
$$

这是保持初始位置、高度、水平姿态、零速度的目标。初始化时把轮子移到接触地面，因此参考高度来自调整后的实际站姿，并不是直接指定 0.6 m。

### 7.2 单步权重

代码采用：

$$
Q=\operatorname{diag}(1600,1600,250,2500,2500,6000,40,40,20,160,160,180).
$$

其顺序与状态一致：前 3 个为角度，接着为质心位置，再是角速度、线速度。这些是经验权重，状态没有做无量纲归一化，不能仅凭数值大小比较不同物理量的重要性。

均匀承重的输入参考为：

$$
\bar u=\begin{bmatrix}\bar f\\\bar f\\\bar f\\\bar f\end{bmatrix},
\qquad \bar f=\begin{bmatrix}0\\0\\mg/4\end{bmatrix},
\qquad mg/4\approx84.59\ \mathrm{N}.
$$

### 7.3 完整目标

与代码等价的目标写为：

$$
\min_U J(U)=\frac12\sum_{k=1}^{N}(x_k-x_{ref})^TQ(x_k-x_{ref})
+\frac{\lambda}{2}\sum_{k=0}^{N-1}(u_k-\bar u)^T(u_k-\bar u),
\qquad\lambda=0.3.
$$

第一项使未来运动接近参考，第二项抑制相对均匀承重力的过大偏离。第二项并不是相邻时刻的力变化惩罚；当前没有显式的 Δu 平滑项、专门的终端代价或终端集合。

### 7.4 转换为 OSQP 形式

定义块对角矩阵和堆叠参考：

$$
\bar Q=\operatorname{blkdiag}(Q,\ldots,Q),\quad
X_{ref}=\begin{bmatrix}x_{ref}\\\vdots\\x_{ref}\end{bmatrix},\quad
U_{nom}=\begin{bmatrix}\bar u\\\vdots\\\bar u\end{bmatrix},\quad
e=b-X_{ref}.
$$

代入 X = SU + b，展开并舍去与 U 无关的常数：

$$
\min_U\frac12U^TPU+q_{QP}^TU,
$$

$$
P=S^T\bar Q S+\lambda I_{144},\qquad
q_{QP}=S^T\bar Q e-\lambda U_{nom}.
$$

这里用 q_QP 表示优化问题的一次项，以免与机器人关节角 qⱼ 混淆。P 为正定矩阵，因为 λ > 0，因而可行时该二次规划有唯一最优解；这不等于已经证明闭环系统稳定。

## 8. 接触约束与摩擦近似

### 8.1 单接触点约束

$$
0\leq F_{zi}\leq mg,
\qquad |F_{xi}|\leq\mu_{MPC}F_{zi},
\qquad |F_{yi}|\leq\mu_{MPC}F_{zi},
\qquad\mu_{MPC}=0.5.
$$

地面只能推机器人，不能拉机器人；水平力要受抓地能力限制。单个点的竖直力上限是整个体重，而不是体重的四分之一，因此允许支撑力重新分配。

真正的各向同性库仑摩擦圆锥通常写为：

$$
\sqrt{F_x^2+F_y^2}\leq\mu_{physical}F_z.
$$

若方形约束与圆锥使用同一个 μ，方形的角部会超出圆锥，不能自动称为保守近似。本项目仿真摩擦系数设置为 0.8，而方形约束最大水平合力为：

$$
\sqrt{F_x^2+F_y^2}\leq\sqrt{2}\times0.5F_z\approx0.707F_z<0.8F_z.
$$

因此在本项目所设定的平面摩擦模型下，优化使用的方形位于系数 0.8 的圆锥内；这并不代表真实轮胎摩擦也一定为 0.8。

### 8.2 矩阵形式

$$
C=\begin{bmatrix}
1&0&-\mu_{MPC}\\-1&0&-\mu_{MPC}\\
0&1&-\mu_{MPC}\\0&-1&-\mu_{MPC}\\0&0&1
\end{bmatrix},
$$

$$
\ell_c=\begin{bmatrix}-\infty\\-\infty\\-\infty\\-\infty\\0\end{bmatrix},
\qquad
h_c=\begin{bmatrix}0\\0\\0\\0\\mg\end{bmatrix},
\qquad \ell_c\leq Cf_i\leq h_c.
$$

对 12 步、每步 4 个接触点堆叠：

$$
G=I_{4N}\otimes C\in\mathbb{R}^{240\times144},\qquad
\ell\leq GU\leq h.
$$

本版假设四个轮子始终可以支撑，没有接触时序变量。接触数虽有记录，但没有用于修改 QP 接触约束；发生抬轮时，模型仍可能要求该轮产生力，这是当前实现的限制。

## 9. 从支撑力到 16 个电机力矩

### 9.1 雅可比与力矩的物理关系

对接触点的瞬时运动，有：

$$
v_{c_i}=J_i(q)\nu.
$$

由虚功关系，地面力产生广义外力：

$$
Q_{contact,i}=J_i^Tf_i.
$$

浮动基座多刚体动力学写为：

$$
M(q)\dot\nu+h(q,\nu)=S_a^T\tau+\sum_iJ_i^Tf_i+Q_{other}.
$$

Sₐ 选择 16 个驱动关节；接触雅可比的关节列记为 Jᵢ,ⱼ。

### 9.2 当前采用的近似力矩映射

在准静态近似下，从驱动关节方程可得：

$$
\tau_{ff}=h_j-\sum_iJ_{i,j}^Tf_i^{MPC}.
$$

这里的负号来自把地面反力项移到方程另一侧，而不是随意选择。hⱼ 来自 MuJoCo 的 `qfrc_bias`，包含重力、科氏和离心偏置，不包含所有被动关节力和转子加速度项。

再叠加关节 PD：

$$
\tau_{raw}=\tau_{ff}+K_p(q_{ref}-q_j)-K_d\dot q_j,
$$

$$
\tau_{cmd,j}=\operatorname{clip}(\tau_{raw,j},-\tau_{max,j},\tau_{max,j}).
$$

参数如下：

| 对象 | Kp | Kd | 初始参考 |
|---|---:|---:|---|
| 腿部关节 | 35 | 5 | hipx = 0；前 hipy = −0.3、knee = 0.6；后腿相反 |
| 轮关节 | 12 | 1.5 | 轮角 = 0 |

PD 的 Kp 单位为 N·m/rad，Kd 为 N·m·s/rad。轮子维持零角度和零角速度属于主动制动，未加入运动学焊接。当前 URDF 的腿部力矩上限为 76.4 N·m，轮关节上限为 21.6 N·m。

### 9.3 这个映射的边界

MPC 只给出期望接触力。关节力矩执行后，实际接触力由机器人和地面动力学共同决定，不保证等于期望力；当前没有接触力反馈闭环或全身逆动力学优化。PD 项可能与 MPC 目标竞争，执行层力矩限幅也可能改变期望力的可实现性。

预测模型中的 mg 与执行层的 hⱼ 分别出现在质心方程和关节方程，并不是对机身重复施加重力补偿。控制链没有把 MPC 的支撑力直接作为外力施加给基座。

## 10. 滚动优化、反馈来源与时序

每次控制循环按以下顺序执行：

1. 读取机身姿态、全身质心和广义速度。
2. 利用雅可比获取质心速度与机身角速度。
3. 每 10 个物理步，更新接触力臂和近似惯量，构建并求解 QP。
4. 取最优序列的第一步四个接触力，在下次 MPC 更新前保持这组力指令。
5. 每个物理步重新计算当前雅可比、动力学偏置和 PD，生成电机力矩。
6. 限幅后执行力矩，推进 2 ms 仿真，再读取新状态。

$$
u_{applied}=u_0^*,\qquad
U^*=\operatorname*{arg\,min}_U J(U).
$$

代码把上次执行的第一步输入重复 N 次，作为下一次 OSQP 的初始猜测。它并没有保存并移位整条最优序列，也没有复用同一个 OSQP 实例，后者是后续可做的性能优化。

| 参数 | 当前值 |
|---|---|
| 物理与底层控制步长 | 2 ms，500 Hz 仿真时间频率 |
| MPC 更新步长 | 20 ms，50 Hz 仿真时间频率 |
| 预测长度 | 12 步，0.24 s |
| 状态 / 单步输入 / 优化变量 | 12 / 12 / 144 |
| OSQP 约束矩阵行数 | 240，每行有上下界 |
| OSQP 绝对 / 相对容差 | 10⁻⁴ / 10⁻⁴ |
| OSQP 最大迭代数 | 3000 |
| 失败处理 | 非成功状态抛异常，仿真停止 |

500 Hz 和 50 Hz 是按仿真时间安排的频率，并不构成 Windows 或 Python 的硬实时保证。当前没有实机级失效回退。

## 11. 实测结果及其解释范围

以下读取已保存的 `results/standing_30s/summary.json` 和 `results/push_30N/summary.json`，不是新的实机实验。

| 指标 | 30 s 站立 | 15 s 仿真，30 N 扰动 |
|---|---:|---:|
| QP 求解次数 | 1500 | 750 |
| QP 失败次数 | 0 | 0 |
| 最大绝对 roll/pitch | 0.005535° | 0.208103° |
| 最大质心高度误差 | 0.18774 mm | 1.05158 mm |
| 最大机身 XY 位移 | 1.55401 mm | 43.96315 mm |
| 平均 QP 构建和求解耗时 | 3.46280 ms | 3.46269 ms |
| 最大单次耗时 | 23.00310 ms | 14.48310 ms |

扰动是在 3.0～3.2 s 期间向机身施加世界 +X 方向 30 N 外力，对应冲量约 6 N·s。站立测试中最慢一次超过 20 ms 更新周期，说明还不能声称严格实时。

姿态、位置和力矩日志每 20 ms 记录一次，表中最大误差是日志采样点的最大值，不保证捕捉到每个 2 ms 物理步的峰值。曲线所绘接触力是 MPC 指令，不是实际接触力测量。最大位移表示整个过程中最大的偏移，不代表最终残余误差。

现有三个自动测试覆盖：均匀承重与摩擦约束、倾斜时的恢复力矩方向、URDF 质量及执行器力矩限幅参数。它们不构成全工况稳定性或真机安全证明。

## 12. 为什么先采用这个方案，以及如何继续完善

先用单刚体凸 MPC，是为了把“力如何影响机身”和“预测优化如何闭环”建立起来。只有 144 个决策变量，本机 CPU 能完成现有仿真测试；完整多体非线性预测和轮式接触约束可在此基础上逐步加入。

当前主要近似与对应的改进方向：

| 当前实现 | 后续改进 |
|---|---|
| 真值状态反馈 | 加入 IMU、编码器、接触观测与状态估计 |
| 小角度姿态近似、忽略陀螺项 | 姿态相关线性化或 SO(3) 模型，加入角动量项 |
| 初始聚合惯量随机身旋转 | 在线更新惯量，或采用完整质心动量模型 |
| 四轮接触永久有效 | 接触检测、支撑时序和摆动脚零力约束 |
| 轮心竖直下移得到接触点 | 计算实际轮胎支撑几何，加入地形法向 |
| 未纳入轮式滚动运动学 | 加入滚动、侧向无滑移及轮速规划 |
| 力矩在执行层限幅 | QP 中加入力矩可实现性，或使用全身控制 QP |
| 没有输入差分代价 | 加入 Δu 惩罚和变化率限制 |
| 单次求解新建求解器 | 复用稀疏结构和求解器，移位热启动 |
| 单组站姿和少量扰动 | 做 PD/MPC 消融、参数扰动、摩擦变化及多方向测试 |

接下来若做轮式前进，应首先扩展轮地接触与滚动约束；若做抬腿行走，应加入步态调度、落脚点、摆腿轨迹和接触切换。不能只把目标速度从零改成非零，就认为完成了轮足行走控制。

## 13. 公式与代码对照

| 推导内容 | 源文件 | 关键位置 |
|---|---|---|
| URDF 导入、惯量与碰撞体 | `../model.py` | `build_model` |
| 初始站姿、总质量、参考状态 | `../run_mpc.py` | `neutral`、`mass`、`reference` |
| 聚合惯量和平行轴定理 | `../run_mpc.py` | `inertia` 累加循环 |
| 状态反馈 | `../run_mpc.py` | `state = np.r_[...]` |
| A、B、d | `../centroidal_mpc.py` | `a`、`b`、`gravity` |
| 多步预测 X = SU + b | `../centroidal_mpc.py` | `prediction`、`offset`、`s` |
| Q、λ、P、q_QP | `../centroidal_mpc.py` | `weights`、`regularization`、`p`、`q` |
| 摩擦与法向约束 | `../centroidal_mpc.py` | `cone`、`constraints`、`lower`、`upper` |
| 滚动执行第一步 | `../centroidal_mpc.py` | `result.x[:12]` |
| 接触力转关节力矩 | `../run_mpc.py` | `torque -= jp[:, vids].T @ force` |
| PD 与力矩限幅 | `../run_mpc.py` | `kp`、`kd`、`np.clip` |

## 14. 阅读后可以直接运行的实验

在 MPC 目录打开 PowerShell，执行：

```powershell
.\.venv\Scripts\python.exe run_mpc.py --viewer --seconds 10 --push 30 --debug
```

第 3 秒观察外力扰动，终端中 `rpy` 对应姿态 η，`f` 对应第一步 MPC 接触力，`tau` 对应限幅后的 16 个电机力矩。先把“状态变化—支撑力变化—力矩变化”对应起来，再修改一个参数观察结果。

建议先在副本中改变 `regularization`：增大会更偏向均匀支撑，减小会允许更积极的力调整，但过小可能激发模型误差与接触振荡。每次只改一项，并比较姿态误差、求解时间、力矩饱和以及是否丢失接触。不要把单次调参后成功站立当作普遍稳定性结论。

## 来源与复现

- 训练仓库：https://github.com/DeepRoboticsLab/rl_training ，提交 `9c0e710421b165a444b2c73e5a9d65ee3fafa299`。
- 模型仓库：https://github.com/DeepRoboticsLab/deep_robotics_model ，子模块提交 `119a332c544fe7cedc48d83754bbc20d8cddcf40`。
- URDF：`../../rl_training/deep_robotics_model/M20/urdf/M20.urdf`。
- 上述控制公式由本项目实现整理，不代表原强化学习仓库提供了这套 MPC。
- 本文是算法与仿真实现说明；软件版本和环境重建方法见上级 `README.md` 与 `requirements-lock.txt`。
