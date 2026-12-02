# 指标口径与判定限制

本次把高台、上楼首阶和下楼姿态指标接入已有 episode recorder。回合统计只在完整 episode 完成时进入滑动窗口；部分初始回合不伪造分母。基础 scalar 输出默认精简，设置 `single_platform.detailed_motion_metrics=True` 才保留大批逐步 Transition/HighPlatform 日志。

## 上楼首阶

- `quality/first_tread_hit_per_attempt`：有前进指令的上楼地形回合中，首阶首次物理支撑完成的比例；即使扫描目标失效也留在attempt分母。一个 episode 只贡献一次。
- `quality/first_tread_bypass_per_attempt`：首阶被确认跨过的回合比例。
- `quality/first_tread_hit_given_known`：在“完成或跨级”已知结果中首阶完成比例。
- `quality/first_outcome_coverage`：有可判定完成/跨级结果的尝试比例。覆盖率低时不能只看条件命中率。

指标按训练回合计，不是每只腿的比例；并步完成仍按 V11 原来的物理 landing event 处理。首阶目标未知/观测失效不会自动记为成功。

## 下楼姿态

- `quality/descent_samples`：后端状态机过程/交接样本数。
- `quality/pose_evidence_coverage`：机身支撑高度、支撑面相对俯仰、至少一条有效后腿大腿/膝几何均可计算的样本占比。
- `quality/pose_envelope_pass_fraction`：有效样本中，现有低机身、大腿收折、后膝范围、支撑相对俯仰成本均未越界的比例。
- `quality/low_body_fraction`、`quality/rear_thigh_tucked_fraction`：分别帮助归因。

这是当前训练几何包络的通过率，不是主观美观评分，也不能替代净空、稳定性或真实碰撞测量。无效几何不计作通过，会降低coverage。

## 高台

- 首前轮支撑率、首前轮干净代理率、立面接触回合率/每回合事件数、四轮支撑率、稳定恢复率、干净代理且稳定恢复率。
- `post_top_pose_pass_fraction` 与 `post_top_vx_mae_mps`：四轮台面确认后的姿态及速度表现。
- `pose_relapse_given_stable`：达到一次稳定恢复事件后，同一回合是否再出现不合格姿态。
- 双高台另报两个台面都完成支撑、干净代理、稳定恢复的回合率，并对每个台面分别报告首前轮干净代理率。

“干净上台”目前只是**轮子干净代理**：所有轮子均记录到越沿且满足4cm几何净空、并且没有墙面代理接触历史。墙面代理依赖当前轮子净力阈值，可能漏掉低于阈值的碰撞；`swept_cross`按控制步间线性插值且只检查轮底，不是物理子步峰值或机身/腿部全身无碰撞证明。因此不要把wheel clean proxy直接标成机器人全身clean success。

首前轮“稳定支撑”沿用原状态机：轮子在台面有效区域、高度容差内、向上力超过15N且垂直占主导，持续确认60ms后才产生支撑事件。它能排除瞬时擦碰/掠过后立即离开的多数情形，但原支撑事件本身不要求跨沿轨迹干净；这轮新增`first_front_clean_proxy_given_support`把支撑确认和轨迹净空、墙面代理历史交叉核对。当前只用于分开统计，**不会拒绝/撤销原稳定支撑信用，也没有新增干净落台奖励**。所以它能发现脏上台，不能保证策略已经学会干净上台；必须看该代理率和wall事件率，且需未来用全身碰撞数据校准。

后续稳定性指指标记录到的平地台面恢复事件、恢复后姿态/速度，以及恢复后姿态回退；不等于整个 episode 永远不失稳，也不测真实硬件。路线成功率仍独立报告，避免将质量定义混入成功判定。

## 精简策略

`detailed_motion_metrics=False` 为默认。保留 episode quality 组、episode window、主要任务成功率、episode时长和平均速度误差；压掉大量重复逐步 Transition/HighPlatform 诊断。高台支撑几何批次P05每250个控制步抽样一次，避免每步大量分位数运算。将开关改为True可用于故障排查。

## 验证

111项 `test_v11*.py` 和3项 episode metrics 测试通过；4个运行文件 compileall 通过。未在Isaac服务器运行，也未重新训练。真实关节/机身碰撞、跨级覆盖率和服务器TensorBoard字段需部署后由训练回合产生，再确认实际日志接线。
