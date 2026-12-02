# 当前OnePolicy的TensorBoard

服务器6006现读取新OnePolicy与旧V11的日志链接树，未移动或改写训练事件文件。新任务后台训练不受查看窗口关闭影响。

## Windows打开

当前已建立本机SSH转发，可在浏览器打开 `http://127.0.0.1:16006/#custom_scalars`。

以后连接断开时，双击本目录的 `打开训练TensorBoard.cmd`，按提示输入SSH私钥口令；再打开上述地址。保持连接窗口打开，Ctrl+C仅关闭查看通道，不停止训练。脚本没有保存口令。

手动命令（PowerShell）：

```powershell
ssh -N -T -i "C:\Users\zhongxin\shixidoc\zhongxin" -p 2222 -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -L 127.0.0.1:16006:127.0.0.1:6006 root@10.12.92.139
```

若16006被其他程序占用，运行 `打开训练TensorBoard.ps1 -LocalPort 16007` 并打开本机16007地址。服务只监听服务器127.0.0.1，通过SSH访问。

## 选择运行与面板

- `OnePolicy_current`：新任务，8192环境、目标30000轮。
- `V11_reference`：已停止的旧V11，对照使用。
- `Dashboard_layout`：只含面板布局元数据，没有训练曲线，可取消勾选。

Custom Scalars提供五组：训练总览、课程与速度门槛、分地形结果、楼梯学习与失败、高台过程。Scalars仍可查看全部原始标签。高台未解锁或缺少相应回合时，相关面板为空是正常现象，不填充假零值。

建议默认只勾选OnePolicy_current，横轴选Step（PPO迭代），平滑0.3～0.6。不要把 `/time` 标签的横轴秒数当作轮数。课程门槛和瞬时失败可降低平滑。服务每10秒读取新增数据；网页按需启用自动刷新或点击刷新。

独立过程标签在 `TrainingMetrics/` 下：`outcome`成功率、`reward`每回合实际加权回报、`failure`原因、`conversion`带分子分母的过程转换、`timing`达成时耗时、`contact`力值与有效样本。上下楼按踏深和步高拆分；下楼当前成功口径为至少两次完整下阶，不能当整段下楼完成率。

新旧任务奖励尺度不同，不直接用总回报高低判断哪套更好；高台成功提前结束，回合较短不一定是失败。旧V11的同名碰撞终止还混有步态违规，不能把它与新任务的纯物理碰撞率直接等同。

## 服务器位置

当前服务配置及日志：

```text
/mnt/afs2/zxmulu/isaac/onepolicy_jobs/onepolicy_stairfix_8192_20261116_110019/tensorboard_current.json
/mnt/afs2/zxmulu/isaac/onepolicy_jobs/onepolicy_stairfix_8192_20261116_110019/tensorboard_current.log
/mnt/afs2/zxmulu/isaac/onepolicy_jobs/onepolicy_stairfix_8192_20261116_110019/tensorboard_view
```

接口验证已确认两个训练run可读、Custom Scalars启用且五组布局可读。检查时新任务有3550个标量标签（其中3344个TrainingMetrics），并读到589轮、stage2；这是当时快照，不是持续更新的状态声明。
