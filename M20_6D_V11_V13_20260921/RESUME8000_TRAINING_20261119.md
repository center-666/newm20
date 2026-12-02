# 2026-11-19 新版恢复8000轮训练

- 新run：`stair_platform_resume8000_20261119_153921`
- Task：`M20-HighPlatform-V11-Foundation-v0`
- 来源：上轮`v11_platform_fresh_reapply_20261118_222356/model_8000.pt`
- 源模型SHA256：`720a33dea1e8d36c51ad39c08b5dcfa2cedfd66ca954eb53c69e23334826ed00`
- resume=true，网络/优化器/迭代恢复；8192环境，seed42，增加22000轮，日志目标8000→30000。
- 非高台环境状态重新创建；双高台导致地形类型表变化，旧高台逐环境level账本未强行套入新布局，保留新版配置初始化。
- 实际容器：`zxmulu-m20-python-20261119-074353-374942`
- 16环境Isaac smoke、一次PPO更新、保存/重载通过；正式训练已核验到8017轮，TensorBoard实际读取到1028个标量标签及双高台163个环境。

## 本轮部署

包括首阶守卫/绕过事件、6D身份跟踪与重投影、下楼承重姿态质量缩放、高台有符号重试塑形/冲击/挤压/稳定行走/后轮转移成本，以及12列单高台+2列双高台（台沿间3.5m平地）。实际env.yaml、agent.yaml归档于`artifacts/resume8000_reviewed_20261119/`。

部署明细、前后哈希、源模型、运行目录见`resume8000_reviewed.json`。服务器作业目录：

`/mnt/afs2/zxmulu/isaac/onepolicy_jobs/stair_platform_resume8000_20261119_153921`

其中source_before、source_snapshot、source_manifest.json保存同步证据。GPU smoke只验证运行、ABI和存取，不证明新策略效果。

## TensorBoard

入口：http://127.0.0.1:16006/#scalars

选择`stair_platform_resume8000_20261119_153921`。本机SSH隧道与服务器接口已验证。`Recovered_15000_console`与`Recovered_8000_console`已移出tensorboard_view，归档到本次job的retired_tensorboard_views；数据未删除，其余历史run保留。

## 上轮checkpoint清理

仅清理上轮精确run目录中匹配`model_<整数>.pt`且编号非2000倍数的普通文件。正式续训确认后删除58个，保留：

`model_0.pt, model_2000.pt, model_4000.pt, model_6000.pt, model_8000.pt, model_10000.pt, model_12000.pt`

未删除上轮event、配置、日志或其他run；未删除本地下载的模型。清理前后再次核验源8000模型哈希。清单见`artifacts/resume8000_reviewed_20261119/retention_completed.json`。

新run仍按配置每200轮保存模型；用户此次清理范围是上轮模型，不是永久改变新run保存间隔。不要将runner恢复早期ETA直接当作可信剩余耗时。
