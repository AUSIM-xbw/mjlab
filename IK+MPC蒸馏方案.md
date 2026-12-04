# IK\+MPC蒸馏方案

# 背景

为了提升整体运控链路的计算效率，考虑使用神经网络蒸馏整个IK\+MPC控制链路。整体任务目标是蒸馏一个“上半身任务空间跟踪控制器”：输入双手和头部的遥操作目标，输出双臂、腰部的关节加速度。因此考虑先用现有 IK\+MPC 做黑盒专家，采用 PyTorch \+ BC \+ DAgger方案，后期依据policy真机表现和任务目标引入强化学习。

**当前的控制链路pipeline**



# Method

### Pipeline



### 网络结构

```Bash
输入特征
├── 当前关节位置 q                     n 维
├── 当前关节速度 dq                    n 维
├── 上一时刻输出加速度 ddq_prev         n 维
├── 左手、右手、头部目标               d_goal 维
└── 必要的目标历史或内部参考状态        d_context 维
                    │
             分别归一化并拼接
                    │
          D = 3n + d_goal + d_context
                    │
             Linear(D, 256)
                    │
                   ELU
                    │
            Linear(256, 256)
                    │
                   ELU
                    │
            Linear(256, 256)
                    │
                   ELU
                    │
             Linear(256, n)
             不加输出激活函数
                    │
          归一化关节加速度 a，n 维
                    │
           ddq = a_scale ⊙ a
                    │
       左臂 + 右臂 + 腰部关节加速度
                单位 rad/s²
                    │
               现有力控模块
```



### 输入

- 双臂\+腰部当前关节位置、速度

    - 关节位置按照上下限进行归一化 waist 0\.03

    - 速度按照0均值速度限制归一化

- 连续控制步历史帧

    - 历史3帧状态位置，速度

    - 上一帧输出加速度

- /target\_pose 双手，头部的末端位姿（补充）



### 输出：

- 所有受控关节的加速度：按照0均值加速度限幅做归一化（加噪声和环境交互）



### 数据生成

- 本体采集真实数据

    - 新增一个 /body\_cmd\_debug 话题，每发一帧 /body\_cmd，就用一条消息把同拍的 q/v/a/effort 一起输出，消息格式用diagnostic\_msgs/msg/DiagnosticArray，这种格式plotjuggler可以直接画出来，ROS Humble 环境也已经有这种格式。

- 合成轨迹（补充）\-\-\- **轨迹生成器**

    1. 随机加速度采样方式

        - 先采样初始关节状态，再生成具有持续时间的随机加速度，通过精确积分得到虚拟关节轨迹，最后用 FK 转成双手和头部的遥操目标

        - 输入：

        ```YAML
        generation:
          # 包含两种方案，随机加速度采样方案和5次谐波方案
          method: random_acceleration
          count: 100
          duration: 20.0
          sample_hz: 100
          seed: 20261202
          candidate_pool: 8
        
          random_acceleration:
            integration_dt: 0.02
            hold_seconds: [0.08, 0.40]
            initial_velocity_fraction: 0.8
            position_bias_probability: 0.35
            coast_probability: 0.12
        ```

        - 输出：

            - 初始状态

            - 遥操轨迹

        - 方法设计：

            - 针对每个关节先采样随机的初始位置速度，采用覆盖引导的方式，针对每个关节在限位内分成N个bin，记录每个bin被抽到的次数，次数越高的概率越低

            - 同时采样加速度和保持时间\[0\.08, 0\.4\]，一定比例的采样会使用位置引导来反向计算加速度，一定比例加速度为0，位置引导是通过采样关节位置的bin的计数来决定，计数越低概率越高

            - 根据位置限位和速度限幅以及当前的状态计算加速度的上下限，clip采集的加速度

- DAgger



### 训练

- 初版现在仿真环境中进行训练，使用同样一组虚拟遥操轨迹输入同时灌入教师和学生policy，通过输出加速度的loss进行梯度回传

- 稳定后加入初始状态的扰动，观测噪声，编码器噪声，惯量等噪声，扩大训练数据分布



### Loss

$L = \frac{1}{n}\sum_{j=1}^{n} w_j\,
\operatorname{Huber}_{\delta}\left(
\hat{a}_j - \frac{\ddot{q}_j^{*}}{a_{j,\mathrm{scale}}}
\right)$

不同关节带不同权重的Huber loss，初始版本可以所有关节同权（MSE也可以，可以对比看看）



### 评测

在真机中和真实ik\+mpc节点对比跟踪末端精度



