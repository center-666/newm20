# 2026-11-19 入阶、净空与训练曲线审查

本轮只读检查服务器、下载社区源码作校验、分析 TensorBoard，并执行纯函数例子；没有修改训练/部署算法，没有重启训练。源码算术反例不是用户实际回放轨迹的复现。

## 运行对象与证据

- 当前 run：`v11_platform_fresh_reapply_20261118_222356`，task `M20-HighPlatform-V11-Foundation-v0`，8192 环境，seed 42，resume=false。
- 服务器容器仍 running；release 为 `/mnt/afs2/zxmulu/isaac/onepolicy_releases/m20_v11_6d_20260921`。
- 远端当前磁盘文件与本地的 high_platform、core、transition、v11_continuous、foundation cfg 五个文件逐字节一致。当前磁盘哈希一致与保存的 env.yaml 是证据，不等同于对进程内 Python 对象逐个取证。
- env.yaml：strict_stair_step_order=true，require_first_l1_before_next_edge=true，require_clearance_at_crossing=false；transition_stair_skip=-1，transition_front_pair_liftoff=-0.5。
- 10400 checkpoint 本地包：`sim2sim_artifacts/model_reapply_10400_20261119`。回放改奖励不能改变已训练模型动作；新奖励必须通过训练产生效果。

## 两段曲线变化

`curves.json` 为当前 run 的 150 个 TensorBoard API 标量序列快照。API 每标签返回约 1000 个抽样点，下表为区间内返回样本的算术均值，不是所有原始迭代的精确均值。`training_changes.png` 不作平滑。不要把 `/time` 后缀横轴当 PPO 轮次。

| 指标 | 800–999 | 1000–1199 | 3800–3999 | 4200–4399 |
|---|---:|---:|---:|---:|
| 总奖励 | 48.69 | 54.39 | 88.33 | 80.89 |
| 回合长度（控制步） | 461.10 | 501.80 | 873.86 | 732.30 |
| gait_level | .786 | .882 | 1 | 1 |
| 地形课程等级 | 2.759 | 2.874 | 4.093 | 4.450 |
| 高台平均等级索引 | 0 | 0 | 0 | 1.601 |
| 高台升档指标 | 0 | 0 | 0 | .607 |

第一段与技能学习、地形等级提高及正则缩放增加一致；不能单凭相关性断定奖励权重导致了某种步态。`rewards.py::update_gait_level_from_terrain_mean` 在平均等级 0–3 之间采用 exp(mean-3)，到 3 封顶为 1；返回样本中约 1271 轮首次出现 1。力矩、动作变化等若干成本乘该系数。没有找到 1000 轮固定切换的依据。

第二段约 4100–4400 轮高台完成奖励、支撑奖励、前向位移与晋级同时显著增加，随后课程提高难度。数据中约 4376 轮最高活跃高度为 .50 m，约 5047 轮为 .75 m（均为抽样定位，且是等级最大值，不是全环境通过率）。本 run 从零开始；不能把数字 4000 与参考 run 的 resume4000 名称混为再次加载模型。

此前仅凭 1900 轮停在 25 cm 就宣称 4 m 距离课程错误，证据不足，本报告更正。到顶路线通过不表示净空、姿态恢复及逐阶落脚全部合格。课程输出的升降比例是 reset 批次统计再经 rollout 聚合，不是全回合总体比率。

## 楼梯入阶的实际缺口

1. `v11_platform_transition.py::adjacent_riser_mask` 在 sequence_started=false 时放行所有有效候选，没有检查候选下平面是否等于起始支撑面。
2. `v11_landing.py::v11_select_next_uncredited_riser` 取首个有效候选。纯函数例子中 valid=[false,true]、候选下平面=[0,.18] 时选择 slot 1。若第一阶完全没被检测并从候选池中消失，第二阶还可能成为 slot 0。因此“slot 0”不等于物理第一阶。
3. `v11_continuous.py` 中 Actor 6D 的 promote_next 仅看第一候选是否有效或距离是否小于 .02 m，不等首阶完成。奖励目标锁定和 Actor 特征选择不是同一状态机。sim2sim_bridge.py::_build_v11 复现了相同距离切换，并非只在回放侧存在。
4. `joint_missed_tread` 要两前轮均承重、在相同更高台面且高于锁定目标才能报警。若一开始锁定第二阶，落在第二阶不会被识别为跳过第一阶；纯函数例子已验证。已有跳阶成本主要是落地后的软成本，不能视为硬禁止。
5. require_clearance_at_crossing=false 不等于删除所有净空奖励，但表示那道真实越沿瞬间净空门不强制执行。楼梯课程当前的到顶/跟踪条件也不等于完整相邻落脚链已验证。

建议：首目标用可靠支撑平面锚定，只接纳 lower_z 与该面相符的上升边；证据不足时不把第二阶冒充 L1。每只前轮在本阶有正确高度、踏面范围和承重证据后才结算；并步/交替允许的精确转移要按用户定义验证，不强迫固定速度下单一节律。Actor 保持相同 6D 维度，但训练/回放共用因果目标跟踪器，先解决首目标身份丢失；不能直接把训练私有奖励账本输入 Actor。

## 高台并非仅靠速度奖励

`v11_high_platform_core.py::bounded_front_progress`：

`lift = clip((z_center - radius)/(H + margin), 0, 1)`，radius=.09 m，margin=.04 m。

满额抬升对应 `z_center >= H + .09 + .04`，即轮底高出台面 4 cm，而不是轮心仅超过 H。台高 25/30/35 cm 时，轮心目标分别 .38/.43/.48 m（相对地形原点）。另有前伸、越沿、前后轮支撑、四轮承重和成功奖励。当前 front lift/reach 权重各 .5，front clear 1，front support 2；事件项用 dt 归一化，与连续速度项不能只比较配置数字。

实际弱点：

- lift/reach 的 best 是整回合最大值，抬到不足高度已经领取部分信用后，落下再到同一高度没有新信用；数值例子见 source_probes.json。超过旧最大高度仍可获得增量，并不是失败后所有奖励都被关闭。
- 前伸进度乘 lift 比例，净空不足仍能取得部分前伸信用，尚无明确的“越沿时净空不足/朝立面推进”的高台专项约束。
- 高台分支屏蔽楼梯专属奖励/惩罚，不能把楼梯的立面碰撞和跳阶成本当成已对高台生效；一般接触安全成本仍需单独区分。
- 本地高台特征用了确认后额外两帧 ring delay，服务器 hp.perception 是两帧确认后直接输出。控制周期 .02 s 下额外约 .04 s；.5–1 m/s 时相当于约 2–4 cm 的行进距离。这是可确认的代码接口差异，但尚未证明是此次失败的主因。

建议的针对性设计（未部署）：

1. 先修观测时序一致性和首阶身份，保留当前 Actor 输入维度、速度分布和课程。
2. 接近台沿且尚未承重时，以 `H+r+margin` 定义逐轮净空不足量；增加有界不足成本，配合台面/速度证据，仅在将发生碰撞的接近区激活。不要无限奖励更高抬腿或整机跳跃。
3. 前伸/越沿信用应结合越沿时真实净空与落点范围，正确支撑继续独立认可接触辅助攀登，不能重新引入“真实滚上台却永远没支撑信用”的旧问题。
4. 对接近立面且净空不足时的向前推进/有效立面碰撞设置针对性成本，奖励安全回撤、重新准备的改善；重试不能简单清空 best 反复刷分。可评估有下降扣回的势差塑形或显式有限重试预算，终止与折扣处理必须一并设计。
5. 保持台顶主动恢复和平地行走的要求；轮子上台成功与姿态质量分开记录。新增轮心净空差、首次越沿不足比例、立面碰撞次数、每回合重试及恢复成功等诊断再做小规模验证。

## DreamWaQ 社区核验

2026-11-19 联网读取 `yusongmin1/Dreamwaq` 的 highplatform 分支，HEAD 仍为 `1144ec132586d10575035d0303c662c5809936b7`；m20.py、m20_config.py 与本地参考逐字节一致。这是该社区分支的结论，不是所有 DreamWaQ 分支都不存在净空奖励。

- [m20.py](https://github.com/yusongmin1/Dreamwaq/blob/1144ec132586d10575035d0303c662c5809936b7/legged_gym/envs/M20/m20.py)：compute_reward（约209行）、_prepare_reward_function（约626行）、tracking（约1008行）、highplatform_yaw（约1051行）。
- [m20_config.py](https://github.com/yusongmin1/Dreamwaq/blob/1144ec132586d10575035d0303c662c5809936b7/legged_gym/envs/M20/m20_config.py)：rewards.scales（约142行）。
- tracking_lin_vel=3、tracking_ang_vel=1.5、orientation=-.2、base_height=-5、collision=-1、highplatform_yaw=-3.5，另有力矩、加速度、动作变化和关节约束；并非只有速度。
- 没有启用 front_force、front_wheel_height_diff 或轮心净空目标奖励。m20.py 约793行只存在对应索引注释，不存在同名奖励函数和非零 scales。
- tracking 用 exp(-xy_error_squared/.25)；base_height_target=.55 是机身离地高度，不能解释成轮心抬升目标。base_height/tracking_ang_vel 的“高台禁用”注释没有对应函数掩码，不能仅凭注释判定。
- m20.py SHA256：6dc53d3383e828fa58d6fb5ac5776d5281804bf9cd4bb0486c9fe15833fffd54。
- m20_config.py SHA256：35e5a2c47db92e0898f40be98c0998a545c5389536ae9fbfbfdf73ae112090e9。

结论：这份社区代码可参考速度/一般成本的实现，但没有现成净空专项奖励可直接照搬。上述改进是针对当前任务提出的设计，不冒称社区原有实现。没有做新轨迹回放、Monte Carlo 或训练改动，用户观察仍需以逐帧射线、所选目标和接触记录作最终复现。
