# M20机载点云与Elevation Mapping CuPy ROS2接入核查

日期：2026-11-19。已下载源码及子模块，未安装ROS/CUDA、未编译、未连接或改变机器人服务，也未修改训练程序。

## 下载结果

- 项目：https://github.com/iit-DLSLab/elevation_mapping_gpu_ros2
- 本地：`../elevation_mapping_gpu_ros2/`
- 分支：`develop`
- commit：`92f32e9620762eacb39d74f5c1d2526db76236a9`
- 子模块`plane_segmentation_ros2`：`1f129e4866dda22bed983e88547f8d5819e555e6`
- 项目README要求ROS2 Humble/Jazzy、兼容CUDA环境和NVIDIA GPU；本次只是Windows本地源码下载，不表示可在Windows原生或RK3588上直接运行。

## 官方资料确认的雷达和话题

这些是云深处公开M20文档中的配置，尚未现场核验用户设备的软件版本/改装情况。

| 项目 | 官方文档内容 |
|---|---|
| 雷达配置类型 | `lidar_type: RSAIRY`，使用RoboSense rslidar_sdk；对应AIRY系列 |
| 数量/线数 | 前后各一台，双96线 |
| 原始雷达IP | 前10.21.33.201、后10.21.33.202 |
| 默认机内点云 | `/LIDAR/POINTS`，`sensor_msgs/msg/PointCloud2`，10Hz，前后拼接 |
| 可选分开输出 | `/LIDAR/POINTS`前雷达、`/LIDAR/POINTS2`后雷达；默认不启用第二话题 |
| 位姿 | `/ODOM`，`nav_msgs/msg/Odometry`，10Hz，依赖localization.service |
| IMU | `/IMU`，`sensor_msgs/msg/Imu`，200Hz，原厂驱动已对齐base_link |
| 机内点云驱动 | `rsdriver.service` |
| 雷达发送配置 | `/opt/robot/share/node_driver/config/config.yaml`中send_separately，默认false |
| 时间 | 文档说明使用PTP同步，NOS作PTP Master |

来源：

1. [M20激光雷达](https://support.deeprobotics.cn/docs/#/259675894)：线数、合并/独立输出、坐标、服务、PTP。
2. [M20外部主机雷达数据接收配置指南](https://support.deeprobotics.cn/docs/#/259675868)：RoboSense SDK、RSAIRY、原始组播端口、外部主机话题示例。
3. [M20 ROS2/DDS话题速查](https://support.deeprobotics.cn/docs/#/259675875)：点云、IMU、ODOM。
4. [M20 ROS2/DDS接口总览](https://support.deeprobotics.cn/docs/#/259675874)：Foxy/FastDDS及版本兼容范围。
5. [M20计算平台与资源分配](https://support.deeprobotics.cn/docs/#/259675885)：AOS/NOS/GOS为RK3588、用户节点优先GOS。

页面通过官网公开文档中心导航及其公开只读API获取；原始JSON保存在`artifacts/m20_lidar_research_20261119/`，不是根据其他型号X30或M20S推测。

## 关键区别：机内已处理点云 vs 外部原始组播

机内AOS/NOS在驱动运行时可以读`/LIDAR/POINTS`；GOS还依赖组播转发链路。默认点云已经完成前后拼接和静态外参变换，实际坐标在base_link下。官方特别注明配置frame_id可能仍写lidar_link，不能仅按这个名字再施加一遍雷达到机身变换。接入CuPy前应检查并规范化消息坐标语义；之后仍需按正确时间戳将base_link变换到重力对齐的odom/map。

外接主机接收原始组播是另一条链路：使用rslidar_sdk自行解码，前组播224.10.10.201、msop6691；后组播224.10.10.202、msop6692。文档中的host_address是示例接收机IP，应按实际网卡配置。原始解码输出不能直接继承原厂已拼接话题的坐标假设，需自行核实雷达外参和frame。

外部驱动可以自定义`ros_send_point_cloud_topic`，官方示例后雷达话题为`/rslidar_points_rear`；它不是M20默认机内输出话题。云深处文档说明V1.1.7及以后支持multicast-relay，服务默认关闭。本次没有启动它，也没有切换send_separately；官方注明机内切分输出可能影响导航/定位和部分自主充电功能，因此不为建图直接改出厂发送模式。

## 部署位置选择

官方文档的AOS/NOS/GOS均为RK3588 ARM板，不是NVIDIA CUDA平台。CuPy ROS2项目因此应优先在外接NVIDIA GPU计算机/符合其依赖要求的Jetson上运行，机载雷达仍使用原有传感器。若只使用原有RK3588，需改选CPU高程建图实现，例如FastDEM，而不是给CuPy换个CUDA版本就能运行。

ROS接口文档列出本体Ubuntu20.04/Foxy、DrDDS基于FastDDS；外接端应匹配FastDDS和domain。文档列出的V1.1.7及以后对外兼容Foxy/Humble/Jazzy是连接参考，不代替实际消息类型、QoS、网络和TF验证。

## 接到现有6D的链路

```text
M20 /LIDAR/POINTS（或外部SDK已校准点云）
  + 对齐时间的位姿 /ODOM 与可用TF
  -> CuPy局部高程融合
  -> GridMap elevation层及有效性/方差信息
  -> yaw对齐裁剪与21x15重采样
  -> 当前台沿/坡面处理和6D提取
  -> [B1,H1,D1,B2,H2,D2]
```

不能把10Hz点云当成50Hz新观测；应保留地图时间、有效性，结合当前位姿查询。不能将未知格填0，也不要把强平滑后的斜坡化台阶图直接用于现有台沿提取器。需要处理GridMap的矩阵顺序、循环缓冲起始索引、yaw变换以及z坐标定义。

`/ODOM`存在不自动代表发布了CuPy需要的TF树；需验证或从odometry消息建立正确TF。融合点云来自两个实际传感器原点，若启用基于单传感器原点的raycasting清理，还需要验证其假设，避免把遮挡区清错。上述适配本轮未实现。

## 机上只读确认命令

```bash
source /opt/robot/scripts/setup_ros2.sh
ros2 topic list -t
ros2 topic info /LIDAR/POINTS -v
ros2 topic hz /LIDAR/POINTS
ros2 topic info /ODOM -v
ros2 topic info /IMU -v
```

下一步需要核验实际点云的header.frame_id、XYZ字段格式、时间戳，以及ODOM的frame_id/child_frame_id和TF。所下载CuPy节点接受PointCloud2的float32 XYZ；驱动消息是否满足要求应以真实数据检查。下载源码不代表已经完成M20实机接入。
