# P1-10 离线 CDR 输入归档

本目录保存离线差分门禁使用的输入资产。归档已经从编译机 Docker
`/workspace/p1_10_inputs/` 复制到本地，并按远端记录重新计算 SHA-256。

## 文件

| 文件 | 来源/用途 | 字节数 | SHA-256 |
| --- | --- | ---: | --- |
| `real_wb.mpcbin` | 从 `data/0807_wb_f_xxx4` 提取的真实 WB CDR 输入 | 21,787,671 | `7287cde6a304f47af2bab67d5d3b43be23260482cac0c6f4ec3052ceea212db1` |
| `real_wb.mpcbin.manifest.json` | 真实输入的来源、topic/type、记录数和参数哈希 | 1,321 | `5879c1af247a37363712ddb1888b33ad72f6a01ec79631c374f80346d6a2d73f` |
| `ddr.mpcbin` | 固定 DDR 合成场景 | 1,081,050 | `60596da7ea51c5648b91ffe9e8e64f3fe42e28a8027c39ab854d86530c77d812` |
| `ddr.mpcbin.manifest.json` | DDR 场景元数据 | 722 | `14f4b5874d7d06febaebe21b1546c6a94f758350034e628a54b0b3416d7337b0` |
| `stop.mpcbin` | 固定 stop 合成场景 | 1,087,845 | `09e09d50d15a377cdcef067323bbe8a364c6a36ff4a97030ed1c4cdbbc084b3f` |
| `stop.mpcbin.manifest.json` | stop 场景元数据 | 833 | `29f9dc29b51da2bda56a98cc35cfbbc5099ab47e8e8f596ccd77a672e8988c79` |

## `.mpcbin` 如何生成

`.mpcbin` 是版本化的 CDR 保真输入归档，不是 ROS 标准文件格式。文件头使用
`MPCINP01`，每条记录保存相对时间戳、topic ID、CDR payload 长度和原始 CDR
字节；因此不会因为反序列化/重新序列化引入浮点或字段顺序变化。

### 真实 bag

在 ROS2 编译容器中执行（需要 `rosbag2_py`）：

```bash
python3 tools/mpc_offline_input_archive.py \
  /workspace/p1_10_inputs/0807_wb_f_xxx4 \
  /workspace/p1_10_inputs/real_wb.mpcbin \
  --params-file \
  /workspace/ws/install/mpc_controller/share/mpc_controller/config/MZ2501_V1.0/controller.yaml
```

脚本读取 rosbag2 SQLite CDR，保留选定的 MPC 输入 topic，并生成同名
`.manifest.json`。manifest 记录来源 bag、首时间戳、记录数、topic/type 表、
缺失的可选 topic、参数文件 SHA-256 和归档 SHA-256。

### 固定 DDR/stop 场景

```bash
python3 tools/create_mpc_deterministic_scenarios.py \
  --output-dir /workspace/p1_10_inputs/deterministic --scenario ddr

python3 tools/create_mpc_deterministic_scenarios.py \
  --output-dir /workspace/p1_10_inputs/deterministic --scenario stop
```

该生成器直接构造固定 100 Hz 的 `body_state`、里程计、FSM，以及 DDR 轨迹或
stop 请求，避免 ROS/DDS/wall-clock 调度让边界场景出现相位漂移。

## 使用与校验

离线 runner 和归档读写代码位于 `test/offline/`，生产节点源码不需要修改。典型
运行链路为：

```text
*.mpcbin -> mpc_offline_runner -> *.mpcout -> compare_mpc_offline_outputs.py
```

在本地校验归档：

```powershell
Get-ChildItem .\offline_inputs -File | ForEach-Object {
  Get-FileHash $_.FullName -Algorithm SHA256
}
```

如果需要重新生成，必须把新归档的 manifest、参数文件哈希、生成器版本和
SHA-256 一起归档。`real_wb.mpcbin` 约 22 MB，普通 Git 提交前应评估 Git LFS
或制品库；当前副本作为本地运行资产保留，避免把大二进制误加入普通提交。
