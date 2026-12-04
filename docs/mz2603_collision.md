# MZ2603：URDF 碰撞胶囊与训练接入

## 定义、来源与装载

碰撞几何的唯一可编辑定义是
[`xmls/mz2603.urdf`](../src/mjlab/asset_zoo/robots/mz2603/xmls/mz2603.urdf)。
它保留源 URDF 的 link、关节连接与坐标、visual 和惯性，删除旧 mesh collision，加入 6 组胶囊。
腰部结构关节与曲柄电机关节的限位已分别与当前仿真配置对齐，
见[结构与电机限位表](mz2603.md#urdf-的结构关节与电机关节限位)。
标准 URDF 用一个圆柱和两个同半径球体的并集表达一个胶囊，共 18 个 `<collision>`。
请同步修改同组的圆柱和球体；装载器会拒绝尺寸或端点不一致的定义。

来源：`mq02_kinematics` 的 `br_feature_demo_express`，提交
`f5298f689870375b92326be6eaa4d716895cec11`：

- `src/solver/analytic_ik/express/core/self_collision_check.cpp`：`gripperCapsules()`、`setBodyCapsulesFromTransforms()`。
- `config/MZ2603_V1.1/analytic_ik_service_node.yaml`：`wbs_solver.self_collision_check`。

`get_spec()` 仍装载 `scene.xml` 的动力学、电机、tendon 和并联机构，再由
[`collisions.py`](../src/mjlab/asset_zoo/robots/mz2603/collisions.py)
读取 URDF `<collision>`，把每个三元组精确合并成一个原生 MuJoCo capsule。
这避免重复计算球体与圆柱接触，也保留胶囊专用碰撞路径。6 个胶囊均为真实模型 geom，默认开启碰撞；
不是渲染器叠加。CAD 质量和惯量、21 台物理执行器及 59 个控制通道保持不变。
源 `source_*.urdf` 保留为不可变来源快照；单独修改该快照不会改变训练碰撞。
直接加载新 URDF 不会自动获得 MJCF 的 PID、tendon、闭链约束，mjlab 应继续使用机器人配置工厂。

## Link 局部坐标（米）

| 胶囊 | 绑定 link | 轴线起点 | 轴线终点 | 半径 |
|---|---|---|---|---|
| 上躯干 | `waist03_link` | `(0,0,0)` | `(0,0.391008887,0)` | 0.14 |
| 下躯干包络 | `base_link` | `(0,0,0)` | `(0.00073909,0,0.1360506350947)` | 0.145 |
| 左/右小臂 | `L/Rarm04_Link` | `(0,0,-0.042)` | `(0.26404,0,-0.042)` | 0.07 |
| 左/右夹爪 | `L/Rarm07_Link` | `(0,0,-0.0338)` | `(0,-0.18,-0.0338)` | 0.04 |

夹爪胶囊从**腕部中心**起算，不能直接把 IK 的 X 方向当成 URDF link 的 X 方向，
也不能把 TCP `arm09_link` 原点当成腕点。URDF 中它沿 arm07 的 **-Y** 方向。
小臂胶囊随肘关节运动；夹爪胶囊随完整腕部关节链运动。

下躯干按用户选择采用固定保守包络：IK 原胶囊的末端是 roll 原点，与固定 pitch 轴原点相距 5 mm。
因此，把“基座→pitch 轴”的胶囊半径从 140 mm 增至 145 mm，即可包住所有“基座→roll 原点”的
140 mm 胶囊。该包含关系不依赖 pitch 上限，仍覆盖 pitch 超过 0.55 rad 软限位的情况。
这里的 5 mm 来自两轴距离，不是 IK 的 `collision_margin`；后者属于 IK 推离策略，未复制为物理接触 margin。

其余 5 个胶囊保持 IK 定义。URDF 原始关节安装角有小数截断，复现 IK 解析链与实际加载胶囊的
128 姿态比较中，4 个臂部胶囊最大端点差为 0.019 mm。
这验证坐标映射，不代表原始 IK 胶囊覆盖全部 STL 表面。此版本没有擅自扩大夹爪，也没有添加 IK 未定义的上臂或支撑柱碰撞体。

## 训练中的碰撞、reward 与 termination

```text
mz2603.urdf 的 collision
  → get_spec() 合并为 6 个 MuJoCo capsule
  → MuJoCo Warp 每个物理子步检测接触并求解接触力
  → ContactSensor 读取机器人自身接触力历史
  → task 的 self_collision_cost / 自定义 reward 或 termination
```

内部碰撞对与 IK 一致：4 个臂部胶囊各对 2 个躯干胶囊（8 对），左臂两个胶囊对右臂两个胶囊（4 对）。
同侧小臂/夹爪之间、上下躯干之间不检查。外部地面和物体可与这些胶囊碰撞；外物需要自身启用兼容碰撞位。
碰撞位为外部场景 `1`、躯干 `2`、左臂 `4`、右臂 `8`；每类 affinity 接受另外三类。
若下游 task 用统一 CollisionCfg 重写全部 contype/conaffinity，将覆盖这里的过滤策略。

mjlab 本仓库的 BeyondMimic 风格 tracking 配置已经有 `self_collisions` reward：
`tracking_env_cfg.py` 中权重 `-10`、接触力阈值 `10 N`；G1 配置另外建立 `self_collision` sensor。
`self_collision_cost` 在有历史时统计有超阈值接触的物理子步。
默认 termination 是超时及 anchor/末端跟踪误差，没有直接的自碰撞终止项。
因此**写入碰撞几何会启用物理接触，但不会凭空为任意 task 增加 reward 或终止规则**。

下游 MZ2603 task 可这样接入（保留其他传感器；替换同名配置避免重复）：

```python
from mjlab.asset_zoo.robots.mz2603 import (
  get_mz2603_robot_cfg,
  get_mz2603_self_collision_sensor_cfg,
)
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.tasks.tracking.mdp.rewards import self_collision_cost

cfg.scene.entities["robot"] = get_mz2603_robot_cfg()
cfg.scene.sensors = (
  *(sensor for sensor in cfg.scene.sensors if sensor.name != "self_collision"),
  get_mz2603_self_collision_sensor_cfg(history_length=cfg.decimation),
)
cfg.rewards["self_collisions"] = RewardTermCfg(
  func=self_collision_cost,
  weight=-10.0,
  params={"sensor_name": "self_collision", "force_threshold": 10.0},
)
```

传感器只测机器人与机器人之间的接触，外物/地面接触不会被算成自碰撞。
每个胶囊取最大接触力，避免接触槽顺序漏掉强接触。`history_length=cfg.decimation` 覆盖整个 policy step；
若改变该长度，惩罚计数尺度也会改变，reward 权重由 task 决定。
这不是 IK 候选姿态的静态碰撞拒绝：训练时动作进入动力学，接触会实际产生反力。
MuJoCo 接触求解允许有限数值穿透，不等同于状态几何硬裁剪。

## 验证与可视化

```sh
PYTHONPATH=src uv run --no-sync pytest tests/test_mz2603_collisions.py -q
PYTHONPATH=src uv run --no-sync scripts/visualize_mz2603_collisions.py
```

测试覆盖：128 姿态下实际关节链与胶囊锚点一致、独立线段距离与真实接触对一致、
下躯干全角度包络、编辑 URDF 改变实际胶囊、CAD 惯量及执行器保持、Warp 环境的接触力进入 tracking reward。

实际加载模型预览：[`urdf_collision_loaded.png`](../reports/mz2603_collision/urdf_collision_loaded.png)。
渲染脚本直接显示模型的 group 1（visual）和 group 2（collision），没有临时添加胶囊。
