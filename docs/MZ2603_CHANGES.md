# mjlab_mz2603 改动清单与交付说明

更新日期：2026-12-01。本文记录 MZ2603 仿真接入相对 mjlab 基线的实际改动，以及下游 task 的接入方式。

## 1. 仓库与版本

|项目|版本或位置|
|---|---|
|个人仓库|[zecheng.ge/mjlab_mz2603](https://code.morphic.cn/zecheng.ge/mjlab_mz2603)|
|实现分支|`feat/mjlab-mz2603-20261201`|
|mjlab 基线|`a982b2105607524dd5f3567e12ae6cbc325113de`|
|机器人迁移源|`motion_control/robot-simulation`，分支 `feat/mz2603-v11-tendon-waist-20261130`|
|机器人源提交|`ed95fa3dfa0e9b8cafef6591f1a3e953113ea2a4`|
|首次迁移提交|`1cfed58c269776673f1507ad9614a62b2efb2a1b`|
|SMR 弹簧与外部 DR 提交|`3ad26fc66afc153bdb4c2ab88904168d562786dd`|

个人项目原名与路径为 `mz2603_supermimic`，现均改为 `mjlab_mz2603`。这是原项目的重命名；本次没有切换默认分支，下面的克隆命令显式选择实现分支。工作目录仍为 `/home/morphic/gitmm-mz2603/mjlab_mz2603`，其 `personal` remote 已更新为新地址，`origin` 仍指向上游 mjlab。

```sh
git clone --branch feat/mjlab-mz2603-20261201 https://code.morphic.cn/zecheng.ge/mjlab_mz2603.git
cd mjlab_mz2603
uv sync --extra cu130 --group dev
```

## 2. 总体架构与职责

```text
下游 task：动作定义、reset 分布、DR 分布、reward、termination
    │ env.step(action)
    ▼
mjlab ActionManager → 结构关节目标（position / velocity / effort）
    │ 每个 1 ms 物理子步
    ▼
机器人执行器
    ├─ NativePidActuator：普通关节的原生 PID 输入
    ├─ ParallelWaistActuator：结构 pitch/roll → 左右电机目标与前馈
    └─ GasSpringActuator：当前 pitch + 已采样参数 → 两根 gas tendon 推力
    ▼
MuJoCo Warp：原生 PID、闭链约束、刚体动力学积分
    ▼
task 读取状态 → reward / termination / observation
```

机器人层负责物理机构与数值参数；task 负责不同任务、随机分布及奖励函数。仿真器不自行采样 DR，也不计算 reward。没有改训练 runner、PPO、网络结构或已有 task 的 step/reset 调度。

## 3. 机器人资产与公开关节

新增目录：[src/mjlab/asset_zoo/robots/mz2603](../src/mjlab/asset_zoo/robots/mz2603)。

|文件|具体内容|
|---|---|
|[mz2603_constants.py](../src/mjlab/asset_zoo/robots/mz2603/mz2603_constants.py)|提供 `get_spec()`、`get_mz2603_robot_cfg()`、`get_mz2603_sim_cfg()`，组装机器人与执行器配置|
|[__init__.py](../src/mjlab/asset_zoo/robots/mz2603/__init__.py)|导出工厂函数、17 个策略关节与 19 个公开关节名称|
|[xmls/scene.xml](../src/mjlab/asset_zoo/robots/mz2603/xmls/scene.xml)|迁移原机器人刚体、关节、原生 PID、rod/gas tendon 与闭链约束；结构侧标称元数据 `waist_structural_effort_limit_nm` 改为 `240 240`，当前不参与运行时限幅|
|`xmls/meshes/*.STL`|迁移双臂、腰部、头部、底座及机构装饰网格|
|[xmls/geometry.json](../src/mjlab/asset_zoo/robots/mz2603/xmls/geometry.json)|提取并联机构 CAD 几何、关节安装变换、锚点与长度参数|
|`xmls/metadata.json`、`xmls/source_*.urdf`|保留资产元信息与源 URDF，便于核对来源|
|[PROVENANCE.json](../src/mjlab/asset_zoo/robots/mz2603/PROVENANCE.json)|记录源提交、资产哈希、依赖版本及 SMR 参数来源快照哈希|

XML 和 mesh 文件保留源资产内容。装载时移除旧 viewer 专用的无质量、无碰撞 mocap 装饰体和场景地面/灯光，真实 tendon、约束、质量和惯量保留。机器人为固定底座；当前通过新 `xmls/mz2603.urdf` 装载并启用 6 个 IK 胶囊碰撞体，替换源模型关闭的 mesh collision。详见 [URDF 碰撞与 task 接入](mz2603_collision.md)。

关节布局：17 个策略关节 = 腰部 yaw/pitch/roll + 左右各 7 个臂关节；19 个公开关节再加头部 2 轴；仿真还有 2 个内部腰部电机自由度，总共 21 个自由度。

**轴层级已核对：yaw → pitch → roll → 上半身。** roll 是 pitch 的子级，roll 轴随 pitch 旋转；不是两根固定世界轴。XML 层级与并联解算变换顺序一致。

## 4. 电机与上游框架适配

本机器人有 **21 个物理 actuator、59 个 ctrl 通道**。原生 PID 的每台电机接收 `pos/vel/ff` 三个通道，因此不能再把 actuator ID 当作 ctrl 地址。

|修改文件|改动原因与行为|
|---|---|
|[actuator/native_pid_actuator.py](../src/mjlab/actuator/native_pid_actuator.py)（新增）|新增 `NativePidActuatorCfg/NativePidActuator`，保留 XML 原生 PID、限幅、延迟及历史；reset 时填充三通道历史值|
|[actuator/__init__.py](../src/mjlab/actuator/__init__.py)|导出新执行器类型|
|[actuator/actuator.py](../src/mjlab/actuator/actuator.py)|分别维护 `global_actuator_ids`、`global_ctrl_ids`，根据 `actuator_ctrladr/ctrlnum` 展开控制通道|
|[entity/entity.py](../src/mjlab/entity/entity.py)|在 EntityIndexing 中分别记录 actuator 与 ctrl 索引|
|[entity/data.py](../src/mjlab/entity/data.py)|读取 actuator 力时使用物理 actuator 索引，并适配派生旋转矩阵读取|
|[envs/mdp/dr/_core.py](../src/mjlab/envs/mdp/dr/_core.py)|按实体随机化 actuator model 字段时使用物理 actuator 索引|
|[envs/mdp/dr/actuator.py](../src/mjlab/envs/mdp/dr/actuator.py)|修正已有电机 DR 的索引选择，避免三通道 PID 下错写参数|
|[sim/sim.py](../src/mjlab/sim/sim.py)|增加 MuJoCo 4 的 `discrete` 积分器配置，补充新后端数据的类型声明|
|[sim/sim_data.py](../src/mjlab/sim/sim_data.py)|按需将后端 quaternion 转为 `xmat/ximat/geom_xmat/site_xmat` 读取视图；不缓存会过期的派生矩阵|
|[sensor/raycast_sensor.py](../src/mjlab/sensor/raycast_sensor.py)、[sensor/tactile_sensor.py](../src/mjlab/sensor/tactile_sensor.py)|配合新后端矩阵兼容视图调整类型引用，保持传感器读取接口|
|[pyproject.toml](../pyproject.toml)、[uv.lock](../uv.lock)|固定支持 native PID 的物理依赖，并锁定可复现安装配置|

依赖固定为 MuJoCo core **4.0.1**、Warp **1.19.0**、MuJoCo Warp 提交 `ee10b56502eb4ff22633cad6f098b97a073df580`。PyPI 同名 MuJoCo Warp 4.0.1 release 不具备这里所需的 native PID；固定提交又以 quaternion 替代了部分派生矩阵，因此需要上表中的读取兼容。`no-sources-package=["mujoco-core"]` 避免依赖内部开发索引把稳定 core 换成 nightly。

## 5. 并联腰部解算与 reset

实现文件：[kinematics.py](../src/mjlab/asset_zoo/robots/mz2603/kinematics.py)、[actuators.py](../src/mjlab/asset_zoo/robots/mz2603/actuators.py)。

|功能|实现|
|---|---|
|逆解 IK|使用源 CAD 几何与分支选择，将结构 `[pitch, roll]` 映射到左右电机角度|
|Jacobian|`J = ∂q_motor/∂q_structural`，float64 中心差分，步长 `1e-6 rad`，批量设备端计算|
|力矩变换|按虚功关系 `tau_motor = solve(J.T, tau_structural)`，再加外部电机前馈 buffer|
|速度变换|回放时可启用 `J(q_target) @ dq_target`；默认训练模式保持源实现的零电机速度目标|
|更新频率|腰部目标与前馈每 5 个物理子步更新并保持；PID 每个物理子步计算|
|动力学闭链|真实左右电机自由度与 rod tendon 约束由 MuJoCo 求解，不直接把电机力矩当作结构力矩|
|reset|将结构姿态投影到耦合允许域，去掉边界向外速度，再用 IK/J 初始化内部电机 q/v 与原生 PID 历史|
|部分 reset|只更新 `env_ids` 对应环境；其他环境的状态、历史和控制相位保持|
|位置指令超限|普通关节直接下发；并联腰部投影到完整名义耦合域，去掉向外速度，再计算 IK 和速度 J|
|数值无效命令|仅非有限、几何无实数 IK 解或奇异映射保持旧指令并锁存 `invalid_command`|
|运行时硬限位|每物理步后普通关节 clip 状态，腰部投影耦合硬边界并同步电机 q/v；去掉向外速度|
|pitch 软上限|0.55 rad 不做硬投影，保留 XML 软约束；可用 `hard_pitch_limits` 单独配置上下边界|

`ParallelWaistActuator.structural_motor_effort` 返回电机贡献对应的结构力矩，不包含弹簧与约束反力。初始化和每个物理子步后的 `scene.update()` 都处理状态硬限位。`compute()` 另外投影并联命令，指令 pitch 上限固定为 0.55 rad，实际状态仍可保留这一侧为软限位；原始 target buffer 不被投影覆盖。软/硬边界配置、异常保护和冲量模型限制见 [限位说明](mz2603.md#指令与状态限位2026-12-01-更新)。

## 6. 气弹簧对齐 SMR

默认参数已从首次迁移的 **550 N/根 + 线性参与** 改为以下 SMR 配置：

|参数|当前值|
|---|---|
|两根总名义推力|1011.9 N|
|每根名义推力|505.95 N|
|零参与 pitch|0.0003817037133890293 rad|
|满参与 pitch|0.025 rad|
|Beta α|4.191686553598485|
|Beta β|10.116712843697588|

```text
x = clamp((pitch_actual - p0) / (pfull - p0), 0, 1)
engagement = BetaCDF(x; alpha, beta)
F_left/right = force_n_left/right * engagement
```

每个 1 ms 子步更新两根 gas tendon 推力，MuJoCo 根据当前几何形成广义力矩。录制 effort 原样回放，执行器不额外生成第二份弹簧补偿前馈。

初始化时用 SciPy `betainc` 生成 8193 点表，运行时在 GPU 插值；100001 点比较验证 CDF 绝对误差小于 `3e-7`。它是近限位有效传力模型，不是气体压缩、温度和摩擦的完整模型。

这里对齐的是 **SMR 气弹簧参数和参与曲线**；当前腰部电机限幅仍是 120 Nm，目标更新仍是 200 Hz，解算仍采用迁移的 CAD 实现。不能把它描述成整个 SMR 控制链的逐项等价复现。

旧配置可通过 `GasSpringActuatorCfg(force_n=550.0, engagement="linear", ...)` 显式选择，用于历史结果复现。

## 7. 外部 DR 接口

实现文件：[mdp.py](../src/mjlab/asset_zoo/robots/mz2603/mdp.py)。

|接口|作用|
|---|---|
|`gas_spring_force(...)`|task EventTerm：采样弹簧强度，支持 uniform、log_uniform、gaussian；支持名义值 scale/add 或绝对力值 abs|
|`shared_between_struts=True`|每个环境的左右弹簧共享一个样本；同一姿态下整体弹簧力矩同比缩放|
|`shared_between_struts=False`|左右独立采样，模拟不对称弹簧|
|`force_bounds_n`|限定推力范围，对样本做截断；不是拒绝采样|
|`gas_springs(env).set_parameters(...)`|外部直接写入已采样的左右推力、零参与角和满参与角|
|`native_pid_gains(...)`|按物理电机名称随机化原生 PID 正增益，避免普通 position actuator 的符号约定被误用|

```python
from mjlab.asset_zoo.robots.mz2603.mdp import gas_spring_force
from mjlab.managers.event_manager import EventTermCfg

cfg.events["spring_torque_dr"] = EventTermCfg(
  func=gas_spring_force,
  mode="reset",
  params={
    "distribution": "gaussian",
    "ranges": (1.0, 0.05),  # 均值与标准差；uniform 时则为下界与上界
    "operation": "scale",
    "shared_between_struts": True,
    "force_bounds_n": (404.76, 607.14),
  },
)
```

`scale/add` 每次从配置名义值重新计算，不会跨 reset 累积漂移；只更新所选环境，参数 buffer 原地修改，不重建模型或 CUDA 图。也可配置 `mode="interval", interval_range_s=(1.0, 2.0)` 在 episode 中扰动。

`add` 的单位是轴向推力 N，不能当作直接添加关节力矩 Nm。几何、转动方向和力臂由物理模型维护。任务如需自定义相关分布，可以先自行采样，再调用数值 setter。

## 8. 下游 task 接入与 reward

```python
from mjlab.asset_zoo.robots.mz2603 import (
  POLICY_JOINT_NAMES,
  get_mz2603_robot_cfg,
  get_mz2603_sim_cfg,
)

cfg.scene.entities["robot"] = get_mz2603_robot_cfg()
cfg.sim = get_mz2603_sim_cfg()
cfg.decimation = 20  # 1 ms 物理步下对应 50 Hz policy
```

task 的 action、observation、reward 和 motion 数据应按关节名称映射。`joint_pos/joint_vel` 包含 21 个仿真自由度，不能直接取前 17 维；action term 的 `target_names` 才是实际排列顺序。

RewardManager 仍按 mjlab 原有调度调用 task 的 reward 函数。能耗类 reward 要区分 `actuator_force`（21 个物理执行器输出）、`structural_motor_effort`（两维腰部电机等效结构力矩）、`qfrc_actuator`（可能含弹簧贡献）。

## 9. 评测脚本、产物与验证

|文件或目录|用途|
|---|---|
|[scripts/validate_mz2603_migration.py](../scripts/validate_mz2603_migration.py)|原 CPU RobotEnv 与 mjlab GPU 轨迹对照；显式选择旧 550 N/线性弹簧，保证与历史源配置一致|
|[scripts/replay_mz2603_bag.py](../scripts/replay_mz2603_bag.py)|ROS2 bag 开环回放、关节统计和末端 FK 评测；可通过 `--spring-model`、`--spring-force` 指定弹簧配置|
|[reports/41waist_effort](../reports/41waist_effort/REPORT.md)|当前 SMR 弹簧评测报告|
|[reports/41waist_effort_linear550](../reports/41waist_effort_linear550/REPORT.md)|首次迁移的 550 N/线性结果存档|
|[reports/SMR_SPRING_UPDATE.md](../reports/SMR_SPRING_UPDATE.md)|两套弹簧结果对比与适用范围|
|[reports/VALIDATION.md](../reports/VALIDATION.md)、[migration_parity.json](../reports/migration_parity.json)|验证命令、环境版本和源轨迹对照数值|
|[tests/test_mz2603.py](../tests/test_mz2603.py)|新增机器人测试：闭链、Jacobian、reset、历史、控制通道、200 Hz 保持、原生 PID DR、Beta 精度与弹簧 DR|
|[tests/test_sim_data.py](../tests/test_sim_data.py)|新增 quaternion 派生矩阵读取实时更新测试|
|[tests/test_tactile_sensor.py](../tests/test_tactile_sensor.py)|修复测试断言隐式把 CUDA tensor 转为 NumPy 的问题，使用 `.item()` 比较标量|
|[tests/test_mz2603_replay.py](../tests/test_mz2603_replay.py)|使用位姿中心差分独立核对末端 Jacobian 速度的原点、方向、单位与参考系|

回放报告已补齐位置与速度三组对比（仿真–实测、仿真–指令、实测–指令）。关节速度直接使用消息字段，末端线速度/角速度由各自的 `J(q)·q̇` 推算；全部关节速度曲线、腰部位置与速度对照图及 CSV 保存在本地。有本地回放结果时，可用 `--from-trace reports/41waist_effort/trace.npz` 在相同轨迹上重新统计，脚本会核对输入 bag 哈希和关节顺序。

验证记录：

- 首次迁移相关回归：306 项通过；SMR/DR 更新后：9 项 MZ2603 专项测试通过。没有将两者相加冒充一次全量测试。
- `make check` 的格式、Ruff 和 ty 均通过。
- 3 组轨迹、每组 800 个物理步的历史源 CPU/GPU 对照：位置最大差 `3.6695e-7 rad`，速度最大差 `7.6563e-6 rad/s`。该结果针对显式旧弹簧配置。
- 轴层级另做 14 组姿态核对：roll 世界轴随 pitch 旋转，IK 对应 rod 长度保持闭合。
- 开环回放 36.940 s，1846 个评分时刻。只用初始实测 q/v 初始化；之后不注入实测反馈。按消息 Header 时间对齐，未拟合时间偏移，评测关闭 DR。

当前 SMR 弹簧配置下，仿真相对实测的腰部 yaw/pitch/roll 位置 RMSE 为 **0.1633° / 0.8041° / 0.0957°**；左右末端 FK 位置 RMSE 为 **11.160 / 11.228 mm**。这些末端指标以实测关节的同模型 FK 为参考，不是独立测量的真实末端绝对精度。

## 10. 当前边界与后续接入注意事项

- `/target_pose` 的顺序和 TCP 定义尚未确认，未据此生成误导性的笛卡尔跟踪指标。
- 头部录制近乎恒定，只验证保持行为；夹爪没有动态自由度，不提供虚构的夹爪误差。
- 原 viewer 的活动 rod/spring 装饰动画未迁移，真实物理 tendon 保留。
- 原 RobotEnv 的全部 fault 位、超时和冻结策略没有移植成全局规则；task 可使用 `invalid_command` 自行定义 termination。
- 未运行下游完整策略训练、4096 环境吞吐或收敛验证。当前交付是可复用机器人仿真接入与验证，不是训练效果验收。
- task 若开启碰撞、改变基础约束或采用不同运动参考，需在自己的任务配置下再验证。

更完整的运行时调用说明见 [mz2603.md](mz2603.md)。可使用 `git diff a982b2105607524dd5f3567e12ae6cbc325113de HEAD -- src pyproject.toml tests scripts` 查看实现差异。


## URDF 腰部限位同步（2026-12-01）

`xmls/mz2603.urdf` 的 pitch/roll 改为结构侧 `[-0.01, 0.55]` / `[-0.52, 0.52] rad`，
结构 effort 元数据同步为 240 N·m。左右曲柄电机关节独立改为有限位 `revolute`，
采用左右相反的电机坐标：左 +X、`[-1.02, 0.01] rad`；右 -X、`[-0.01, 1.02] rad`；
各 120 N·m、18 rad/s。右侧轴、限位、IK/J 以及位置/速度/力矩映射已同步，
通过新旧坐标动力学等价检查。结构关节坐标保持不变。
[参数表和软/硬限位语义](mz2603.md#urdf-的结构关节与电机关节限位)。


## XML 默认姿态与 pitch 下限（2026-12-01）

- `scene.xml` 新增 `home` keyframe：Head1=-0.2、Head2=0、waist pitch=0.025、roll=0 rad，
  内部曲柄同步闭合，PID 输入在 mjlab reset 时初始化。头部角度核对自 SMR 1959 comm_proxy V1.1 配置。
- 机器人工厂从 XML keyframe 读取默认姿态，用于 mjlab 默认 reset 和 default-offset action。
- MJCF 与并联指令/reset/状态投影的 pitch 下限统一为 0.025 rad；上限 0.55 rad 状态软限位保留。
- SMR 的 0.025 rad 是气弹簧全作用阈值，零作用阈值约 0.0003817 rad，二者间为 Beta 过渡。
  按用户更正，本次不改 URDF。具体来源及原生 MuJoCo keyframe 使用说明见 `docs/mz2603.md`。
