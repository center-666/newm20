# M20 混合地形策略完整技术报告

审查日期：2026-11-19（北京时间）。本报告以正在运行的 `v11_platform_fresh_reapply_20261118_222356` 的保存配置、服务器源码和本地待部署修改为依据；不是仅整理历史对话。服务器证据的精确采集时间、路径和SHA256见 [evidence.json](artifacts/project_report_20261119/evidence.json)。

**项目现状：一个共享的63维Actor，在Isaac中同时学习普通地形、上下楼、坡道和单级高台；课程与奖励通过地形掩码分支，部署到MuJoCo时只使用Actor和观测/动作桥接器。今天的楼梯首阶新守卫、高台重试/撞墙/稳定恢复奖励仍只在本地，服务器尚未使用。**

阅读顺序：先读第1–3节确认对象，再读第4–9节理解感知、任务和奖励，第10–14节理解训练、日志与部署，第15节看限制与后续验收。附录给出全部配置奖励及高台实际分发倍率，不只列“主要几项”。

## 1. 哪些东西正在运行，哪些尚未生效

| 对象 | 当前事实 |
|---|---|
| 生产task ID | `M20-HighPlatform-V11-Foundation-v0` |
| 参考历史run | `v11_stair_review_resume4000_20261118_115124`；它从旧模型4000轮恢复，不是task ID，也不是独立源码仓库 |
| 当前run | `v11_platform_fresh_reapply_20261118_222356`；seed42、8192环境、从零30000轮 |
| 当前容器 | `zxmulu-m20-python-20261118-142432-358405`；本次核验running |
| 本次检查最新checkpoint | `model_11400.pt`；报告生成期间训练继续，不能将其称为永久最新 |
| 本地已下载回放模型 | `model_reapply_10400_20261119/checkpoint.pt`；不是11400轮，完整来源记录在该包provenance.json |
| 服务器源码根 | `/mnt/afs2/zxmulu/isaac/onepolicy_releases/m20_v11_6d_20260921` |
| 本地训练源码 | `DeepRobotics_M20/M20_6D_V11_V13_20260921` |
| 本地MuJoCo工作台 | `DeepRobotics_M20/M20_V11_HighPlatform_50_80cm_rough5cm_resume` |
| 服务器已生效 | 原Foundation楼梯/坡道恢复、严格相邻落阶、双前腿抬起软成本、高台接触信用、距离课程、采样后聚合优化 |
| 本地待部署 | 11月19日首阶承重面守卫、训练/回放楼梯选择与确认同步；高台有符号势差、冲击/挤压成本、稳定恢复2.5分 |
| 尚未实现 | 高台sim2sim额外两帧延迟对齐；风险接近时速度奖励缩放；更完整的按高度/速度首撞与重试回合统计 |

当前作业目录：

```text
/mnt/afs2/zxmulu/isaac/onepolicy_jobs/v11_platform_global4_20261116_203411/
  fresh_from_zero_reapply_20261118_222356/
    launch.py
    training.log
    logs/rsl_rl/M20-V11-Platform-Foundation/
      2026-11-18_14-25-40_v11_platform_fresh_reapply_20261118_222356/
        params/{env,agent}.yaml
        model_*.pt
        events.out.tfevents.*
```

启动wrapper在运行train.py前将release下的`source/rl_training`置顶。仅检查task名或路径相同不足以证明源码版本相同：release曾多次原地更新，必须关联启动记录、保存配置、源码manifest和checkpoint。此次归档13个服务器源码文件并与本地逐文件比对；运行配置与本地新增奖励确实不同。磁盘源码核验不等于直接读取Python进程内所有函数对象。

### 1.1 必须更正的历史判断

1. **“190410一定加载错目录”并未得到证实。**此次取回的`old_190410_launch.py`同样置顶release；之前未使用wrapper的导入探针只能证明默认editable路径，不足以推断那个训练进程。不能把训练停在25cm归咎于已证实的导入错误。
2. **“4m距离课程错误导致永远无法晋级”证据不足。**当前run在约4000轮后实际晋级，后来最高活跃高度达到75cm。早期停滞与长期不可达不是同一结论。
3. **“最近64回合60%成功率晋级”是更早高台版本。**指定的resume4000参考run及当前run均使用4m距离课程；其`source_before`保存的是部署前版本，不能冒充该run最终加载版本。
4. “沿同一release修改”不等于从旧run逐字节快照重放了全部补丁。已有部署manifest记载前后哈希，本报告不将没有独立证明的来源关系写成事实。
5. `190410`的12个checkpoint与event文件已按用户要求删除，元数据仍在；这不是当前新run，也不是删除所有旧模型。

## 2. 项目结构与运行链路

```mermaid
flowchart TD
  A[launch.py: explicit release path] --> B[train.py: Isaac AppLauncher]
  B --> C[Gym task registration + Hydra env/agent config]
  C --> D[V11PlatformTrainingEnv]
  D --> E[terrain / robot / scanners / contacts]
  E --> F[observations: 63D policy + 568D critic]
  F --> G[V11MixedPlatformRunner -> V11ContinuousRunner -> PPO]
  G --> H[16D actions -> delayed PD -> physics]
  H --> E
  E --> I[reward state / terminations / per-terrain curriculum]
  I --> G
  G --> J[checkpoint + YAML + TensorBoard]
  J --> K[MuJoCo observation/action bridge -> deterministic Actor]
```

`config/.../deeprobotics_m20/__init__.py`注册Foundation；环境配置直接继承原始V11 Continuous配置，再挂上transition、高台与统计分支。`v11_platform_training_env.py`负责终止前回合统计及reset后的日志补发。`v11_continuous_runner.py`是RSL接口兼容层，不是新算法；`v11_high_platform_cfg.py::V11MixedPlatformRunner`再增加高台课程存取与回合日志。

仓库保留V11-FD、V12、V13系列和GRU等实验分支，但当前run没有启用这些任务。不能因为公共runner包含GRU代码就称当前策略是GRU，也不能将名为teacher_gated的课程理解为当前使用教师网络蒸馏。

## 3. 机器人、仿真与动作接口

| 参数 | 当前运行配置 |
|---|---|
| GPU/引擎 | 单GPU cuda:0；Isaac Sim 5.1环境路径；IsaacLab工程目录2.3.2，安装包版本0.54.2 |
| 实测库版本 | Torch2.7.0+cu128、RSL-RL5.0.1、TensorBoard2.21.0、Gymnasium1.2.1 |
| 步长 | physics=.005s，decimation4，控制/渲染间隔=.02s |
| episode | 最长20s，即1000个控制步；8192环境并行 |
| 名义出生高度 | .58m；关节初值前hipy=-.3、前knee=.6，后hipy=.3、后knee=-.6，hipx和轮角0 |
| 腿部执行器 | 12个位置目标，PD80/2，配置effort76.4、velocity22.4，DelayedPD延迟0–1执行器缓冲步 |
| 轮执行器 | 4个速度目标，stiffness0、damping.6，effort21.6、velocity79.3，armature=.00243216，延迟0–1 |
| 动作缩放 | hipx=.125rad，其余腿关节=.25rad；轮速度5rad/s |
| 动作顺序 | FL三关节、FR三关节、HL三关节、HR三关节，再FL/FR/HL/HR四轮 |
| 策略动作clip | ±100，属于很宽的数值裁剪；不能当作实机安全限幅证明 |

源码用`hl/hr`表示后腿，`fl/fr`表示前腿；“RL”口语与这些名称不能直接混用。关节极限成本、执行器力矩/速度限制、碰撞终止分别是不同层的机制。

`use_fabric=true`，CCD和enhanced_determinism关闭，PhysX配置已归档。固定seed不能保证不同GPU/库版本/代码改动后逐步一致。仿真接触力是净接触力，不等于分离出的台面接触对法向冲量。

## 4. 地形生成与分类：两条不同的信息链

**环境使用地形列ID分配命令、reset、课程和奖励；Actor使用几何射线证据，不直接输入地形ID。**分类掩码不会作为额外one-hot送入63维Actor。几何感知错误与环境列分类错误必须分别排查。

共同网格11行×100列，单块8×8m、border20m，curriculum=true，禁用terrain cache；一般地形初始等级上限5。等级是行索引，不是直接厘米标签；楼梯/坡度等按生成器difficulty生成，高台另有精确高度表。

| 类型 | 列ID | 比例 | 参数与含义 |
|---|---|---:|---|
| flat | 0–9 | 10% | 平地 |
| pyramid_stairs | 10–24 | 15% | 本任务下楼列；台高8–22cm、踏深30cm、平台宽3m、border1m |
| pyramid_stairs_inv | 25–53 | 29% | 本任务上楼列；同高深范围，从低处往外上升；不能按inv名称误判 |
| boxes | 54–63 | 10% | grid_width=.45m，grid_height_range=.025–.20m，平台宽2m |
| random_rough | 64–73 | 10% | noise_range=.01–.16m、noise_step=.01m，border=.25m |
| hf_pyramid_slope | 74–79 | 6% | slope_range0–.4，非角度；.4约atan(.4)=21.8° |
| hf_pyramid_slope_inv | 80–85 | 6% | 同范围，反向坡形 |
| single_high_platform | 86–99 | 14% | 单次上升立面，25/30/35/…/75cm，共11档 |

高台网格坐标face_x=3m，地形origin在立面前1m；相对出生参考台沿x=1m、台面末端x=6m。任务范围x∈[-.7,5.7]、|y|≤1.2m；感知/支撑走廊比完整地块窄。

**当前训练并不是“碎石最多5cm”。**那个数值出现在本地工作台说明/目录名，不能覆盖上述服务器保存配置。MuJoCo固定地形与训练随机地形不相同。楼梯训练踏深固定30cm；本地可调25/35/40cm属于泛化测试，不是已验证覆盖的训练分布。

## 5. 地形感知与观测处理

### 5.1 传感器与坐标

| 传感器 | 采样/用途 |
|---|---|
| v10_pgtt_scanner | 21×15=315射线，网格2×1.4m、间隔.1m，中心前移.25m、yaw对齐，每.02s更新 |
| height_scanner | 17×11=187射线，1.6×1m、间隔.1m，供Critic等使用，每.02s |
| height_scanner_base | .1×.1m小网格、.05m分辨率，用于某些局部高度成本 |
| contact_forces | .005s更新，history_length=3，轮/机身接触和支撑证据 |

射线从z偏置20m向下投射到`/World/ground`；这是仿真高程传感器，不代表已经接通真实激光雷达。`_elevation_points_yaw`输出xy相对机身、yaw对齐，z保持world高度。通过转置/翻转统一网格语义，不能随意将z也改成相对高度而仍使用world台面阈值。

### 5.2 楼梯边缘提取

`v11_edge_geometry.py`用相邻高度跳变减去两侧背景坡度估计，残差≥.03m才确认不连续台沿；缺失邻接证据的扫描边界默认不判台阶。楼梯高度8–22cm，容差.002m，走廊半宽.2m。连续坡面另以梯度≥.12、半宽.35m、至少4个样本识别，仅用于环境恢复状态，不伪装成台阶高度特征。

提取器可生成三个候选面，当前Actor/主要落阶状态取前两个。上升为正H、下降为负H；保留已越过至-.3m的原始几何，最小台沿间距.15m。

### 5.3 63维Actor与568维Critic

| Actor切片 | 含义 | scale/噪声配置 |
|---|---|---|
| 0:3 | 机身角速度 | scale.25，均匀噪声±.2 |
| 3:6 | projected gravity | scale1，均匀噪声±.05 |
| 6:9 | vx/vy/wz命令 | scale1 |
| 9:25 | 16关节相对位置 | scale1，噪声±.01；轮角名义屏蔽，不作为里程信息 |
| 25:41 | 16关节速度 | scale.05，噪声±1.5 |
| 41:57 | 上一动作 | scale1 |
| 57:63 | `[B1,H1,D1,B2,H2,D2]` | 当前任务clip±2，scale1 |

Actor没有直接base_lin_vel、地形标签、奖励阶段、失败账本、教师动作或完整高程图。当前网络没有RNN、没有多帧观测堆叠；上一动作与感知缓存不是历史编码器。

Critic为60维本体/命令（相对Actor增加3维线速度、去掉末尾6D），加187高度扫描、315干净高程、6D干净几何，共568。Critic无Actor噪声；不含已移除的45维高台账本。非对称信息帮助价值估计，部署Actor仍只需63维。

### 5.4 当前服务器的确认、延迟与首阶缺口

楼梯前向命令门>.05m/s；Actor anticipation距离.02–1.2m。两帧连续确认、两帧迟滞、两步输出延迟；高度噪声std=.005m、距离std=.01m、2%frame hold。确认期间和延迟期间的几何/奖励状态并不相同：奖励使用干净的物理几何，不能把Actor的B位当成接触事实。

运行版本会在原始首候选无效或距离<.02m时把第二候选提升为Actor首组特征。奖励侧虽锁定相邻台阶，但初始sequence_started=false时没有起始支撑面约束。因此漏检第一阶后可把第二阶当首目标；这是可构造的代码缺口，尚未对用户每条回放逐帧复现。

### 5.5 本地待部署首阶修复

新增`stair_entry_geometry_guard`，只在Foundation新配置开启；原始V11默认false，旧checkpoint缺少开关时sim2sim默认仍走旧观测合同。

- 奖励侧以至少两只同平面承重轮、含一个后轮锁定起始面；候选lower_z须匹配该面。第一次前轮抬起不抬高参考，episode reset清空。
- Actor只用已有射线下方小面x∈[-.16,.04]、|y|≤.20，至少4点且具有纵向跨度，面高度跨度≤.04m；不把reward账本注入Actor。
- 上楼不再仅因距离小就换下一阶；候选下平面要匹配可观测当前台面。跨面/缺测时不猜测。该20cm采样区短于25cm窄踏面。
- 目标高度/距离跳变后重新确认；训练与MuJoCo共用纯torch模块，逐帧延迟链已经CPU对比。

这是目标身份和观测合同修复，不是强制机械关节轨迹；不能保证任意策略物理上绝不跨级。射线小面在跨面时会暂时无目标，GPU运行和训练效果仍待验证。

### 5.6 高台观测

高台几何在.248–.752m范围、距离约[-.30,1.5]m内提取，输出`[1,H,D,0,0,0]`，两帧确认后覆盖普通楼梯6D。不直接用terrain ID伪造Actor特征。对扫描边界高立面有单侧几何补充，以免大台沿恰落在最后一格被漏掉。

**仍存在的接口差异：服务器高台确认后直接输出；MuJoCo bridge确认后额外读两帧ring缓存。**约40ms差异在.5–1m/s相当于2–4cm位移。前几轮楼梯时序修复没有改高台路径；必须明确留为待办，不能宣称整个感知已完全一致。

## 6. 命令采样、reset与课程

### 6.1 命令不是一套全局均匀分布

基础范围vx[-2,2]、vy[-1,1]、wz[-2,2]，heading[-pi,pi]，10s重采样。普通地形保留特殊样本：静止20%、纯侧向2%、纯前后2%、纯转向20%、其余56%普通采样；部分heading命令由误差换算角速度。

**楼梯最终覆盖这些普通分配**：上下楼均前进vx∈[.1,2]，vy=wz=0，记录当前路径方向和起点。`soft_alternation_command_split=false`，没有按上下楼另设速度课程。当前env的`curriculum.command_levels=null`，不能因命令类注释而声称开启命令范围课程。

**高台再次独立覆盖**：vx∈[.5,1]，vy=wz=0，在重采样时抽取并保持，不每控制步随机跳命令。高台朝世界+x，普通地形站立/转向样本不混入高台。

### 6.2 reset

上楼列按四个入口方向选取接近路线，台沿前.9–1.4m，横向±.25m、yaw扰动约±15°；下楼与普通地形走继承reset路径，不能将“上楼对齐reset”说成全部地形对齐。

高台reset到立面前1m，横向±.1m、固定朝向、根速度零，并把实际高度等级映射到相应地形行。普通reset参数中的±1m位置、±.3rad姿态并不直接施加到这段高台根状态覆盖，但其它随机化事件仍可能影响它。

### 6.3 普通地形与楼梯课程

高台包装调用`v11_teacher_gated_terrain_levels`处理其他列。归一化回合跟踪分数由奖励累计量除以20s及奖励权重得到，线/角速度取较小值。

- 普通地形：超时且tracking>.50晋级；非超时或tracking<.32降级。
- 楼梯：晋级另需forward_progress>.45；上楼另需`platform_confirmed`到顶确认。楼梯forward_progress<.20也触发降级；晋级优先。
- 达到最高等级再晋级时随机回放等级。
- Foundation关闭soft_alternation_curriculum_gate；默认strict_ordered_gate=false，未启用V13.1严格完整链课程。`strict_stair_step_order=true`是奖励目标选择开关，不等于课程已经要求完整无跳阶链。

到顶确认是状态机事件，不是对每级都漂亮落脚的独立判定。普通地形课程也不是简单4m位移课程。

### 6.4 高台课程

`start_immediately=true`，初始每个高台环境随机分配0–5级，即25–50cm，并非等非高台均值4才开放。`platform_gate_mean_level=4`仍保留作配置/诊断，但立即开启时不构成等待门槛。

对完整结束回合，在reset前计算d=x_end-x_start：

\[
up=(d>4),\qquad down=(d<|v_x^{cmd}|\,20\,0.5)\land\neg up.
\]

一回合最多升/降一级，最低25cm，75cm再次通过后随机回放0–10级。当前高台命令下，降级距离阈值5–10m看似超过4m晋级线，但由于晋级优先，超过4m仍升档，不是不可满足的双重条件。首轮随机缩短回合通过实际观察步数校验排除，避免错误累计。

**成功路线、质量恢复与课程是三个口径。**现有路线奖励用4m，恢复质量单独记账，完成恢复不提前终止，避免机器人刚恢复就reset、永远走不到晋级线。历史64回合成功率和20%独立回放课程已不是当前执行路径。

### 6.5 gait_level：训练中真实变化的成本缩放

`gait_level`来自非高台课程更新后的平均等级，0<m<3时为exp(m-3)，m≥3封顶1；m≤0设0。若干力矩、加速度、接触/动作成本还会乘它。因此配置weight不变，实际成本仍随地形能力增长。它不是每1000轮或每4000轮固定切换，也不代表一种步态类别。

## 7. 楼梯步态、落阶与离阶恢复

### 7.1 上楼信用链

原始V11双候选台沿→世界坐标目标锁定→逐前轮净空进度/跨沿→正确高度、踏面范围、接触力和连续支撑→落阶事件→更新相邻目标。主函数为`_v11_alternating_landing_state`。

当前开启strict相邻选择，已经完成某阶后，下一台阶的lower_z需匹配上一阶upper_z；目标丢失不立即放弃，防止遮挡导致重复领同一面。下一台沿形成踏面上界，阻止把直接落到更远台面当成当前阶成功。

两前轮共同落在更高台面可触发漏阶检查及resync；这是软惩罚/重同步，不是物理禁止。若初始目标就误选第二阶，现有检查可能漏掉首级，因而需要第5.5节本地修复。

轮半径.09m，目标净空margin=.01m，支撑容差.04m，连续承重确认3帧约60ms。`require_clearance_at_crossing=false`意味着实际越沿瞬间的专门净空门未强制开启；仍有先前净空累计与相应奖励，不能说完全不查净空。

### 7.2 步态偏好不是简单“任意动作都可以”

`soft_alternation=true`取消原始强制某一侧先动的部分限制；strict候选筛选仍区分上一完成侧、相邻阶及两侧就绪。独立first_lead_l1=.5、后续landing_event=1；双前腿失去支撑且向上速度>.15m/s时有-.5连续成本。

**需要保留的语义审查点：**当前`l1_credit_contract(...allow_simultaneous_front=False)`在strict模式下抑制“双前轮同帧完成”的首/后续事件奖励。它不等于“两个前轮同时抬起”的运动检测；一前轮完成后状态机还会推进目标。因而不能仅凭soft_alternation名称声称已完全实现用户期望的“同一级先后并步与交替都同等结算”。应以FL/FR分别落在L1的具体轨迹检查，不在报告中替代码作保证。

### 7.3 下楼与后腿

下台沿出现即预先arming，遮挡时保留后腿跟随阶段；前部完成后追踪后轮到达与承重。后腿跟随宽限25控制步（.5s）、超时上限200步（4s），后轮滚动一致性scale=.5。下楼完成奖励3、跟随延迟-.5、滚动不一致-.2。

后膝80°–140°是由髋/膝/轮几何算出的夹角软范围，不是电机关节角硬限位；成本按超出范围/20°平方并封顶。后大腿相对躯干矢状面角至少30°，尺度12°，抑制整条腿贴躯干折叠；不是固定关节目标。相关约束只在相应承重/下楼阶段启用。

### 7.4 楼梯与坡道恢复

见过实际台沿/坡面后，在其消失且没有更高障碍时启动恢复，确认时间.02s，.5s平滑增加。新台阶/高台/坡面出现时释放平地恢复，避免仍在攀爬就强制收腿。

至少两轮承重才开始部分恢复；≥3轮且支撑高度差≤.035m才完整执行平地恢复。跨级支撑时按.2缩放，不把不同高度支撑误认为水平地面。目标机身净高.52m、关节默认姿态自由偏差.15rad，均为软惩罚条件；下楼另有支撑平面插值净高.43m与过度低头/全腿收缩成本。

几何支撑面估计会在接触不足时失效关闭对应项；没有凭空用无支撑轮高度构造地面。坡道检测只驱动恢复时序，Actor仍无坡度角专用输入。

## 8. 当前服务器高台奖励与状态机

高台分支在同一Actor内按环境掩码工作，不是另一网络。每步状态缓存以common_step_counter和dirty mask避免重复更新；所有终止/奖励读取同一物理步账本。

1. 接近固定face，读取真实台高。
2. 前轮有界抬升/前伸进度；目前服务器是整回合best正增量，首次初始化不发进度奖。
3. 前轮悬空净空扫掠越沿可获额外clear奖，但台面支撑信用独立于扫掠记录。
4. 每只前轮台面区域正确、轮底高度容差.055m、向上净力>15N且竖直占优，持续.06s发一次2分；后轮同类支撑每轮1.5分。
5. 至少一只已确认前轮当前承重即可开启后腿抬升/前伸，不要求双前轮同时承重。
6. 四轮真实支撑持续.20s确认top，发2分；只保留六槽账本最后一槽有效，不能把旧rear_lift/rear_clear阶段预算重复加进来。
7. top后恢复时钟继续走，不因短暂卸载归零；恢复.5s渐变。当前两轮支撑、净高≥.45m、gravity_z<-.97、髋膝超出.35rad部分均方<.03，持续.4s确认恢复。
8. 恢复后前进.5m、速度误差<.2m/s形成quality_success_seen；路线净位移>4m单独发12分且每回合一次。终局退回4m以内仍按路线失败，不追回已支付的路线事件。

当前高台线速度奖励覆盖继承项，使用5*exp(-((vx-cmd)^2+vy^2)/.25)，各阶段均保留；路线进展权重2，用世界+x速度/命令、侧向抑制、攀爬阶段.5缩放和姿态因子。总奖励高不等于首次无撞墙：路线奖励与quality_seen都没有单独统计首次冲击。

## 9. 奖励系统如何阅读：权重、符号、分发、dt缺一不可

总单步奖励是所有有效term经过函数、mask、阶段缩放、权重与dt后的和。某些函数本身返回负数，正weight仍是惩罚，如world_forward_deficit、path_lateral_deviation、non_wheel_leg_contact等；不能看到weight=+2.2就称“鼓励撞腿”。

事件项不统一：高台支撑/成功等函数除dt，实际一次收益等于weight；某些继承楼梯term直接返回事件/成本，仍会被RewardManager乘dt。不能把所有落阶weight都直接当一次到账分值。具体函数为准，见[服务器全部奖励与高台倍率](artifacts/project_report_20261119/reward_inventory.md)。

### 9.1 普通/楼梯主要项

线速度5、角速度3；z速度-2、xy角速度-.06、水平姿态-.5、腿力矩平方-2.5e-5、腿加速度-2e-7、轮加速度-1e-7、关节限位-5；action_rate=-.014、action_smooth=-.025、undesired_contacts=-1、contact_forces=-.00015。楼梯另有路径、前进不足、落点、髋参与、膝过伸、非轮触地/拖擦、轮落地冲击等，完整配置一共列于附录。

transition新项：净高-1、后腿拖拽-.5、低头-.5、后膝-.5、后大腿-.75、恢复后腿姿态-1、顶部前轮多余抬起-.5、下楼身体塌陷-2、全腿缩起-.5、漏阶-1、双前腿向上离地-.5。

### 9.2 高台并不继承所有这些项

`reward_dispatch`对高台执行`reward_scale`；默认未列出的继承项缩放为0。以姿态成本0、恢复完成的代表值看：

| 继承项 | 接近 | 攀爬/前支撑 | 上台恢复后 |
|---|---:|---:|---:|
| 线速度 | 1 | 1 | 1 |
| 偏航速度 | 1 | .25 | 乘exp(-pose_cost) |
| action_rate/smooth、lin_z、ang_xy | 1 | .10 | .10→1 |
| 力矩、腿/轮加速度、接触力 | 1 | .25 | .25→1 |
| hipx名义角 | 1 | .25 | .25→1 |
| hipy/knee、水平姿态、静止姿态 | 0 | 0 | 0→1 |
| 关节限位、undesired_contacts | 1 | 1 | 1 |
| 楼梯落阶/双前腿/漏阶、joint_mirror、原路径专项等 | 0 | 0 | 0 |

某些函数内部还乘gait_level，因此该表不是最终绝对权重。`is_terminated`和`bad_orientation_penalty`在高台分发默认0不表示终止判据被删除；奖励惩罚与环境reset是两回事。

### 9.3 本地新高台风格项（尚未生效）

- 四个抬升/前伸项权重仍各.5，改成gamma*Phi_next-Phi_previous；下降扣回，重试有上升反馈；paid轮冻结势值。
- 非timeout终止修正下一势值为0；timeout保留以配合bootstrap。Runner检查potential_gamma与PPO gamma一致。
- 净空不足、接近立面、向-x净力>40N且水平占优，再有本步/前步接近速度>.15m/s，判冲击代理；-.75/次，脱离约60ms才重置事件锁存。
- 持续低位挤压按缺口和压力归一化，最大1.5分/秒；不是每帧扣1.5。轻微触沿、足够净空或正常台面承重不触发同项。
- 在旧恢复链后，当前良好姿态/承重、vx误差<.2、|vy|<.15、|wz|<.3、世界+x速度>.1持续≥.5s，并在该连续区间净前进≥.5m，额外+2.5/回合一次；中途失稳重新计时。
- 没有加高台双前腿抬起惩罚；单腿先上与双腿蹬起都允许。支撑、路线12分、失败固定1分、速度权重及4m晋级不变。

这些成本使用几何与净接触力代理，不是精确碰撞冲量；40N等阈值尚待真实运行标定。闭环势差例子通过不代表已证明完整学习算法不变性或所有形式都无套利。参见[实现说明](PLATFORM_STYLE_IMPLEMENTATION_20261119.md)。

## 10. 终止与随机化

### 10.1 终止

运行配置含20s timeout、base_link接触>1N的illegal_contact、bad_orientation_2、front_riser_collision及高台范围。高台成功终止为None，terrain_out_of_bounds为None。高台bad_orientation替换为gravity翻转或|pitch|>1.25rad或|roll|>.75rad，其余高台被包装的特定终止屏蔽；timeout/illegal_contact不屏蔽。

楼梯front_riser_collision读取去抖后的立面接触，softalt路径还调用自身termination逻辑；并非任何瞬时接触就一刀切。按历史需求未恢复“两轮失支撑60ms立即终止”。

### 10.2 保存配置中的随机化

| 时机 | 配置 |
|---|---|
| startup | 静/动摩擦各[.35,1.5]、恢复系数[0,.7]，1024材质bucket |
| startup | 非base质量倍率[.85,1.15]、base质量增量[-1,3]、惯量倍率[.85,1.15] |
| startup | base质心x/y±.03m、z±.02m |
| reset | base外力及外力矩范围[-10,10] |
| reset | 关节position倍率[1,1]、velocity[0,0]；这一项没有姿态随机幅度 |
| reset | 刚度/阻尼倍率[.85,1.15] |
| interval | 每10–15秒设置xy速度扰动，各[-.5,.5] |
| observation/actuator | Actor观测噪声、6D噪声/丢帧/延迟、DelayedPD缓冲延迟 |

当前push使用通用`push_by_setting_velocity`，保存配置没有高台排除掩码；与社区“高台不施加推力”的实现不同。reset外力的持续作用和具体执行次序应依Isaac实际运行理解，不能把配置范围直接解释成独立每帧随机脉冲。

## 11. PPO与训练技巧的真实设置

| 项目 | 当前run |
|---|---|
| Actor/Critic | 各512/256/128，ELU，Actor63→16，Critic568→1 |
| 探索 | Gaussian、state-independent log std，初始std1 |
| 标准化 | Actor/Critic obs_normalization=false，empirical_normalization=false |
| rollout | 每环境24控制步，每轮196608 transitions；每环境仿真时间.48s |
| 更新 | 5 epochs×4 mini-batches=20次批次优化/轮，批大小约49152 |
| PPO | clip=.2，value_coef1，clipped value loss，entropy=.003 |
| return | gamma=.99、GAE lambda=.95 |
| 优化 | Adam，初始lr=.001，梯度范数clip1 |
| 自适应lr | desired_KL=.01；KL>2倍目标则lr/1.5、最小1e-5；0<KL<目标/2则lr×1.5、最大1e-2（已核已安装PPO源码） |
| advantage | normalize_advantage_per_mini_batch=false；已安装实现对整rollout做标准化，不等于不做advantage normalization |
| 其它 | rnd_cfg=null、symmetry_cfg=null、无教师蒸馏、无行为先验、无当前启用的GRU |
| 保存 | 每200轮checkpoint；从零30000轮，resume=false、pretrained_v11_checkpoint=null |

总预算约58.98亿环境transitions（8192×24×30000），不是30000个episode。游戏/仿真时间、PPO轮次、TensorBoard wall time不能混用。20秒回合意味着同一rollout仅覆盖部分回合。

训练入口启用TF32，cudnn.deterministic=false、benchmark=false；初始随机episode长度分散reset高峰。RSL在timeout奖励上加入价值bootstrap；真终止与timeout需要区分，这也是本地新势差修正不能把所有done统一清零的原因。

`V11ContinuousRunner`将Isaac旧policy配置转换为RSL5.x actor/critic配置、移除不兼容beta、检查63D/16D接口，不偷偷增加深度编码器。当前Critic568维来自保存配置与实际smoke；公共runner中的某些Critic检查对非GRU只是读取实际维度，不能把它当作独立严格568验证。

### 11.1 效率优化到底改了什么

- 高台诊断按高度把多个指标stack后index_add，一次分组归约，减少逐高度反复取子集与CPU同步；height表和stage权重缓存。
- episode统计先把多个GPU量打包，一次detach/cpu转移，再逐回合放入64长度窗口；避免每个指标各触发一次GPU→CPU。
- 每控制步只更新一次奖励状态，reset后按dirty/env_ids局部清理。
- 回合指标每PPO iteration独立写TensorBoard，避免通过每控制步通用logger再次平均。

目标是统计与采样后的等价聚合，不是改PPO采样分布或减少环境数。CPU测试验证部分指标口径；没有独立A/B吞吐与学习效果实验，不能承诺严格无性能差异或具体加速百分比。

## 12. TensorBoard与曲线解释

看板本机入口`http://127.0.0.1:16006/#scalars`，SSH转发到服务器127.0.0.1:6006，每10s刷新。当前run alias为`high_platform_fresh_v11_platform_fresh_reapply_20261118_222356`。隧道进程结束会导致本机不可达，不表示训练或服务退出。

三个统计层次必须区分：

1. `Train/mean_reward`是所有地形混合的训练指标；高台只有14%，不能替代高台质量。
2. `HighPlatform/.../front_support/restored/...`多为活动环境当前步的锁存阶段占比，再按rollout聚合；有些名字含total的tensor也经rollout平均而出现小数。
3. `TerrainEpisodes/...`按已完成且完整观察回合统计，最近64回合窗口；无样本不输出，缺失不是0成功。上楼v11_top_confirmed、下楼at_least_one_completed_descent_step、高台platform_success不是同一含义。下楼“至少完成一阶”不能称整段下楼成功率。

`platform_quality_success_seen_rate`表示曾经恢复后前进/跟踪达标，不保证终局姿态或首次无撞墙。本地新stable_recovery比它更强调连续区间，但依然不是所有时刻姿态合格证明。新wall事件尚未部署，不能从当前曲线直接读到新增冲击次数。

约1000–1300轮gait_level随地形提高至1，正则强度变化；约4100–4400轮高台开始明显晋级，采样难度改变，奖励/回合长度短暂回落。没有证据显示第1000或4000轮固定重置网络或换权重。早期25cm停滞后来消失。

最近一次11331轮快照中，最近约500轮API样本的高台路线通过窗口比率均值约95.5%，quality_seen约91.0%；最高活跃高度75cm。注意：这是日志样本均值，非全部原始episode汇总，也非MuJoCo10400模型成功率。源数据与图见[曲线审查](artifacts/curve_entry_audit_20261119/README.md)、[高台快照](artifacts/platform_style_review_20261119/curves.json)。

![当前从零run训练变化：1000与4000轮标线](artifacts/curve_entry_audit_20261119/training_changes.png)

图是此前同日取回的TensorBoard抽样快照，不随服务器实时刷新；显示未经平滑的采样值。不能凭奖励单条曲线认定网络“学会了某一种腿序”。

## 13. sim2sim：模型能做什么，桥接器做什么

本地回放使用checkpoint.pt+同run env.yaml+agent.yaml；Actor可导出TorchScript，输入63维、输出16维。10400包已核远端/本地SHA256，导出与重新加载在探针输入上输出一致。这个测试不证明整个MuJoCo与Isaac动力学或感知完全一致。

MuJoCo真实射线→桥接器构造观测→确定性Actor→关节位置/轮速度目标→MuJoCo动力学。奖励、课程、PPO、Critic都不在回放时替策略抬腿或修正姿态。更改本地奖励不会让已有checkpoint自动改动作。

当前可用Python为`../lidar_m20/.verify-venv/Scripts/python.exe`。一些旧ps1仍指向已经不存在的teacher_single_policy环境，应以实际路径为准，不照抄过期README。

```powershell
cd 'C:\Users\zhongxin\shixidoc\DeepRobotics_M20\M20_V11_HighPlatform_50_80cm_rough5cm_resume'
& '..\lidar_m20\.verify-venv\Scripts\python.exe' '.\scripts\tools\m20_workbench.py' --bundle '.\sim2sim_artifacts\model_reapply_10400_20261119'
```

重点差异：单侧高台与社区坑地形不同；训练楼梯踏深30cm、工作台可调；接触力/摩擦/碰撞体/执行器延迟实现不同；高台6D额外两步延迟未对齐；旧模型部署曾统一适配25–75cm感知范围，不能当作所有历史模型原观测合同不变。楼梯新守卫由保存配置开关决定，旧包不静默开启。

本项目没有完成实机闭环验证，不能从sim2sim可运行推断sim2real已具备安全部署条件。

## 14. 历史修改轨迹与社区参照

| 阶段 | 主要变化/目前位置 |
|---|---|
| 原始V11 | 连续双台沿6D、前轮落阶状态机、上下楼课程；保留为基准，不能替换成V11-FD/V13 |
| Foundation早期 | 新增楼梯离阶/下楼后腿姿态恢复，后加入单级高台；早期40–80cm/成功率门槛已非当前参数 |
| 高台信用修订 | 改为25–75cm、逐轮承重；真实滚上台不因未悬空扫掠而失去支撑奖；后轮可在一前轮支撑时跟随 |
| 指定resume4000 run | 同Foundation从4000权重续训；部署后已用4m距离课程与路线/质量分离 |
| 11月18日步态/恢复 | 相邻台阶、前腿风格软约束、后腿软范围、坡道/楼梯/高台后主动恢复；日志聚合优化 |
| 当前从零run | seed42，随机初始化，沿同release wrapper；新日志目录，不是resume4000权重延续 |
| 11月19日本地 | 首阶承重面及楼梯观测同步；最新高台有符号重试塑形、冲击/挤压与稳定恢复奖励；尚未部署 |

社区DreamWaQ highplatform固定commit为1144ec132586d10575035d0303c662c5809936b7。它使用Isaac Gym、57维本体+5帧历史、DreamWaQ历史/latent模型、4096环境、默认30万轮、entropy=.01；当前项目是Isaac Lab、63维单帧、8192环境、3万轮、entropy=.003，两者不能直接共享模型。

社区高台实际vx0–1m/s、无高台随机推力、航向偏差>30°终止，奖励包含速度/姿态/机身高度/碰撞/航向；没有启用轮心净空专项奖励。默认配置、实际执行代码与公开模型训练履历是三层证据，不能把默认resume=false作为其公开模型一定从零训练的证明。[完整社区设置](STAIR_ENTRY_AND_COMMUNITY_SETTINGS_20261119.md)。

## 15. 验证边界、已知风险与后续验收

本地累计相关CPU检查79项已通过：高台31、最新风格7、楼梯entry8、落阶integration9、transition24。包含真实state/reset函数、训练与sim2sim楼梯时序片段、终止/timeout、奖励dt计量、闭环重试、事件去抖等。此前服务器版本有16环境Isaac smoke、一次PPO更新和checkpoint重载记录；**今天新增的两轮修改没有对应GPU smoke或新训练成绩**。

| 风险/待办 | 含义与验收方式 |
|---|---|
| 首阶跨两级 | 本地入口守卫有纯函数/状态机反例回归；还需真实场景首阶ID、轮轨迹、承重与目标日志 |
| 并步语义 | 双前轮同帧完成抑制与双前轮同时抬起是两件事；逐条验证用户希望的同一级先后并步，不能只看alternation_compliance |
| 高台撞墙/重试 | 新40N/.15m/s阈值未标定，净力代理可能混入其他接触；需要首撞率、持续挤压时长、重试次数/成功率 |
| 观测时序 | 高台训练/部署额外延迟差异仍存在；固定同checkpoint对齐再判断奖励是否导致失败 |
| 有符号势差 | 每项尺度和gamma检查已加；真实终止/时间截断以及价值bootstrap需GPU验证，不能只凭一个闭环例子作全局保证 |
| 回合指标不完整 | 新风格日志目前主要为步级频率；TerrainEpisodeMetrics白名单尚未完整纳入新style项和全部按高度/速度桶，需要补回合积分诊断 |
| 来源追踪 | 共用release可被后续覆盖；需要每次启动记录完整manifest，比较运行配置与本地配置，不能只比task ID |
| 大范围回退 | 不再随意将4m课程换成60%成功率，也不把初始等级改成25cm，除非另有明确实验目的；用户取消的max_init=0已撤回 |
| 功能验证≠学习验证 | 测试通过只证明所覆盖分支、数值与ABI；不能证明75cm稳定通过、动作美观或泛化 |

后续部署前应至少：核定当前补丁范围→保存完整源码及模型来源→补高台感知时序一致性检查→独立小规模Isaac/PPO/timeout/reset运行→确认全部奖励和诊断落盘→再按用户选择决定续训或新run。报告阶段不执行以上训练动作，不删除或覆盖现有训练资产。

## 附录与复核入口

- [服务器证据清单](artifacts/project_report_20261119/evidence.json)：实际路径、时间、SHA256、本地/远端一致性。
- [服务器保存的env.yaml](artifacts/project_report_20261119/env.yaml)、[agent.yaml](artifacts/project_report_20261119/agent.yaml)、[实际启动wrapper](artifacts/project_report_20261119/launch.py)。
- [全部奖励和高台分发倍率](artifacts/project_report_20261119/reward_inventory.md)。
- [当前本地/服务器差异](artifacts/project_report_20261119/local_vs_server.diff)：已核关键文件逐行对照；本轮不重新运行验证或训练。
- [楼梯最新修改说明](STAIR_ENTRY_AND_COMMUNITY_SETTINGS_20261119.md)、[高台最新实现](PLATFORM_STYLE_IMPLEMENTATION_20261119.md)、[高台设计方案](PLATFORM_STYLE_REWARD_PROPOSAL_20261119.md)。方案中的可选项目不自动算作已经实现。

历史Markdown中“当前”“未同步”等文字均可能对应当时日期；判断现在以本报告快照及实际运行配置为准。本报告不改写历史文件来掩盖旧结论。
