# Hotel / Express RViz 交互

本工具以当前 `config/MZ2603_V1.1/analytic_ik_service_node.yaml` 的 general 段初始化
express Solver；生产数值配置不改动。左右手柄都是 `base_link` 下的实际输入控制点
`Larm09_link` / `Rarm09_link`。拖动一侧时保留另一侧请求目标，完整双臂事件经过
现有 AnalyticPreprocess FIFO、标定和 `Solver.step`。外层不访问底层运动学模型。
显示周期为 20 Hz，只有 POSE_UPDATE 调用求解；KEEP_ALIVE 和空闲不求解。

初始姿态使用配置 reset home。接受的输出经 init 返回的腰部 direction/output_sign
映射成物理关节，发布到本地显示后才 recordPublication，并作为下一轮理想模拟反馈。
失败保持上一显示关节且不提交历史。此工具不运行实机 Runtime/物理 reset，不发布
控制器指令，不把理想反馈当成实机反馈；生产 Preprocess/Solver 的实现未改动。

## MZ2603 模型来源和构建

用户最终指定 `mq02_urdf` 的 `br_feature_demo_express` 分支 MZ2603_V1.1，
不能用 main 的 V1.0.1/V1.0.2 替代。2026-11-26 使用远端分支提交
`17edbc41d152b624cb905b6c873223751391ce08`；本地同名分支较旧、没有 V1.1。
模型/mesh/并联腰运动学源文件提取到临时目录，未切换或修改用户 URDF 工作区。
实际 TCP 显示和误差来自独立 URDF 原始 origin/axis 链；并联被动杆件复用该分支
`parallel_waist_kinematics.cpp`，不复制其算法。

以下命令可在 zsh 中执行（launcher 自身使用系统 bash）：

```zsh
urdf_repo=/home/robot/Documents/WorkSpace_moqi/ros2_ws_whole_body/src/mq02_urdf
mkdir -p /tmp/ik-mz2603-express-description
git -C "$urdf_repo" archive 17edbc41d152b624cb905b6c873223751391ce08 \
  urdf/MZ2603_V1.1 meshes/MZ2603_V1.1 \
  src/parallel_waist_kinematics.cpp src/parallel_waist_kinematics.hpp \
  | tar -x -C /tmp/ik-mz2603-express-description
# 在已有 ROS/项目依赖构建环境中：
cmake -S . -B /tmp/mq02-solver-boundary-build \
  -DIK_RVIZ_DESCRIPTION_SOURCE=/tmp/ik-mz2603-express-description
cmake --build /tmp/mq02-solver-boundary-build \
  --target rviz_solver_bridge rviz_waist_bridge -j4
bash tools/rviz_interact/launch_mz2603.sh --domain 193 --session /tmp/ik-mz2603-live
```

`IK_RVIZ_BUILD_DIR`、`IK_RVIZ_DESCRIPTION_DIR` 可覆盖启动器默认路径。
目标是本地可视化，设置 ROS_LOCALHOST_ONLY=1，发现域中其他节点即拒绝启动；
域冲突时换域，不能停止其他节点。日志及精确子进程 PID 保存在 session 目录。
关掉本次 RViz 或向 session.json 中 launcher pid 发送 SIGTERM 会回收本次子进程。
不要使用 killall/pkill。当前桌面实例 PID 以 session.json 为准。

## 交互与诊断

- 选择 Interact，拖箭头平移、拖圆环旋转；左橙色、右蓝色。
- 绿色 REACHED：URDF TCP 误差在显示阈值内（1 mm / 0.005 rad）。
- 黄色 APPROXIMATE：求解器接受近似结果，仍显示实际位置/姿态误差。
  超远目标可能由原算法裁剪，不可将 accepted 误称为精确到达。
- 红色 FAILURE / INVALID_TARGET：显示保留姿态；非法 frame/四元数不进入求解。
- 小球是实际 URDF TCP，连线连接实际 TCP 与请求目标。
- `/ik_mz2603/status` JSON 包含关节 q、请求、分侧误差、序号及 solver_calls；
  `/ik_mz2603/joint_states` 仅驱动显示。耗时只测 step，不代表实机性能。

## 本次验证

2026-11-26 两个适配 target 构建通过；真实 InteractiveMarker feedback 回归覆盖
左右分别移动、保留另一侧目标、URDF TCP 位置误差 <0.4 mm、禁用 roll 保持 reset、
非法四元数不求解、远目标明确显示近似、有限目标求解失败保持关节、恢复以及空闲
不重算。独立测试域与用户域分开；不对用户正在拖动的会话发送验收目标。
GUI 已观察到 V1.1 模型、双手柄、状态及服务连接；不宣称实机验证或全量回归通过。

测试必须启动全新的独立 `--no-rviz` 会话，再执行：

```zsh
PYTHONNOUSERSITE=1 /usr/bin/python3 tools/rviz_interact/check_session.py --domain 196
```

## MZ2501 V1.2

使用当前仓库 `config/MZ2501_V1.2/analytic_ik_service_node.yaml` 的 hotel 后端，
以及用户 mq02_urdf 工作区 `urdf/MZ2501_V1.2/robot_description.urdf` 和同型号 meshes。
无需并联腰 bridge。两个输入控制点是 Larm08_link / Rarm08_link；general 的
operator_passive、waist1_mode=active 和所有限位/碰撞配置保持原样。升降目标固定
为配置 reset home 0.16 m，pitch/yaw 参与生产求解。没有新增腰部操作手柄。
每侧仅在 publishable 时更新该侧关节；失败侧保留反馈，成功侧仍可发布。

```zsh
cmake --build /tmp/mq02-solver-boundary-build --target rviz_solver_bridge -j4
bash tools/rviz_interact/launch_mz2501.sh --domain 199 --session /tmp/ik-mz2501-live
```

话题前缀为 `/ik_mz2501`。启动器、退出和诊断语义与上文相同。
2026-11-26 独立域 198 回归通过：左右拖动、另一目标不变、0.16 m 升降保持、
非法四元数不求解/不更新关节、远目标近似、恢复和空闲不重算；两个小幅目标测试
的独立 URDF TCP 位置误差均 <0.01 mm。酒店算法对有限难目标可能返回保持或
近似，不能沿用物流测试坐标强行断言 publishable=false，也未改算法制造失败。
GUI 已验证模型、双手柄和服务连接。只属本地模拟，不代表实机精度或性能。

酒店新测试会话使用 `--no-rviz` 后运行：

```zsh
PYTHONNOUSERSITE=1 /usr/bin/python3 tools/rviz_interact/check_session.py --domain 198 --model hotel
```
