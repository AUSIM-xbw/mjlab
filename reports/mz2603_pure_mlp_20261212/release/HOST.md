# MZ2603 纯 MLP 的 200 Hz 仿真接口

本轮仅针对双手遥操、固定 5 ms 控制、1 ms 物理步长、腰部 roll 锁零的 MZ2603。上游在 `base_link` 下发目标。宿主读取实测反馈、组装历史并执行加速度。网络只做一次前向，输出 16 轴绝对关节加速度。关节排序以发布包的 `contract.json` 为准。

## 每一拍发生什么

1. 以轨迹初始接收时刻为零点，在 `now_ns = 0, 5000000, ...` 接收截至本拍到达的事件。事件只包括源时间、到达时间和 `[3,7]` 位姿，三个槽位依次是左手、右手、项目兼容的腰部槽位。单手位姿为米制 xyz 和 xyzw 四元数。模型只读取双手。未提供的一侧用 NaN 标识。宿主不在线插值，不预读未来包。
2. 取仿真器返回的 59 维反馈。前 38 维为 19 轴实测 q 和 v，随后是双手和头部相对于基座的 FK。模型读取其中的可控 16 轴和两只手。第一次用受控轴实测 q 初始化命令，命令 v 和上一次 a 初始为零，此后由执行回执接续。
3. 宿主保留 25 ms 内已到达的目标以及一个更早的锚点。原生 Teacher 的 15 ms 求解窗口属于教师内部。模型没有 MPC，直接利用可见窗口。网络端没有 FK、IK、Jacobian、MPC、样条、递归、历史缓存或手工增益。
4. 静态 ONNX 吃一个 FP32 `[1,384]`，输出 FP32 `[1,16]`，单位 rad/s²。已有归一化输出尺度折入最后一层。无需再次乘尺度。训练时的附加预测头不导出。
5. 有效跟踪时请求等于网络输出。无有效输入、接收中断超过 40 ms、无可用手、异常包或明显目标突跳时，宿主按现有执行器的约束请求制动。这里显式保留原始 `acceleration`、送给执行器的 `request` 和实际 `receipt.acceleration` 三个量。不可把三者混用。超 150 ms 后观测历史重建，执行器仍沿用自己的上一拍回执。它与 Teacher 的完整状态机存在差异。
6. 调用原生执行器完成约束、积分和全目标构型的前馈，拿到 `position, velocity, effort, acceleration, endpoint_ns`。把这份回执送入仿真，每拍用五个物理子步。下次读取新的实测 q/v/FK 和刚才的执行回执。若另一层再次改变了回执或动作，此处的闭环假设就失效。每条独立轨迹开始前重置宿主并重置仿真。

## 384 维输入

| 索引，左闭右开 | 宽度 | 含义 |
| --- | ---: | --- |
| 0–20 | 20 | 双手最近有效目标相对实测 FK 的 18 维差值和本拍双手有效标志 |
| 20–70 | 50 | 实测 q/v、双手 FK，姿态表示为旋转矩阵前两列 |
| 70–118 | 48 | 命令 q/v 与实测 q/v 的差、上一拍实际执行加速度 |
| 118–120 | 2 | 最近窗口包的源时间年龄和传输延迟 |
| 120–252 | 132 | 前五个事件和更早的一个锚点，各含相对最新目标的 18 维差值、双手有效位、年龄和延迟 |
| 252–256 | 4 | 本拍是否接纳、同拍多包数、保留零位、距重建的时间 |
| 256–352 | 96 | 5 和 20 ms 前的实测 q/v 与当时可知的上一拍执行 a |
| 352–384 | 32 | 60 和 200 ms 前的实测 q |

较早 q/v 以相对量输入，刚开始时用第一帧补历史。时间表示、缩放与裁剪以 [features.py](../source/src/mjlab/tasks/mz2603_distillation/unified/pure_mlp/features.py) 和 [观测缓存](../source/scripts/mz2603_mlp_observer.cpp) 为准。位置、姿态和速度的缩放均在网络之前执行，网络没有额外隐状态。

## 单模型结构

空间分支 70→512 并经过两个 512 宽残差块。历史与执行分支为 314→256→256。拼接后的 768 维特征经 768→768、三个 768 宽残差块和 768→256→16 输出动作。各残差块为两层全连接与 ReLU、跳连。推理一共 5,568,528 个参数。输入改变后只复用了 D6 的空间主干与归一化量，首层按新坐标变换权重。新分支、融合、控制与训练用辅助头另行训练。

## 使用

需有项目源码、相同的机器人资源、约束版原生执行器、ONNX Runtime、发布目录中的 `observer.so`、`normalization.npz`、`policy.onnx` 和 `contract.json`。观测库在本地 x86_64 编译。执行器和仿真器由调用者拥有。仅提供 ONNX 文件时，需要调用者严格复现宿主的观测和回执历史。

```python
from contextlib import closing

from mjlab.tasks.mz2603_distillation.unified.pure_mlp.host import open_policy
from mjlab.tasks.mz2603_distillation.unified.runtime import ArrivalQueue

# bundle 是模型目录，executor 为已开启的项目约束执行器。
# episode、env 和 feedback 使用项目已有的回放与仿真接口。
queue = ArrivalQueue(episode)
with closing(open_policy(bundle, executor)) as controller:
    for i in range(ticks):
        now_ns = i * 5_000_000
        step = controller.step(now_ns, feedback, queue.advance(now_ns))
        receipt = step.receipt
        # 让仿真器实际执行该回执，并更新 feedback 后再继续。
```

可直接运行的闭环示例见 [mz2603_mlp_host_check.py](../source/scripts/mz2603_mlp_host_check.py)，其中包含原生执行器构造、回执下发、仿真步进、第二次顺序回放和逐拍核对。使用 `reset()` 后时间从零开始。异常导致执行不完整时，丢弃该条轨迹，先重置仿真及宿主再继续。

主评测使用项目既有的离线 200 Hz 目标包。它从历史遥操录制构造，包含离线重采样及合成到包时间。独立的原始到包对照直接使用录制的目标和时间。两种输入具有不同的参考可用性。部署时不能把约 50 Hz 输入的实测效果替换为离线 200 Hz 结果。本轮没有进行 RK3588 或实机试验。
