# Stage 6 机型配置证据

## 判定

| 门禁 | 结果 | 证据 |
|---|---|---|
| YAML 唯一键与可解析性 | PASS，4 profiles | `config_validation.json` |
| 声明/消费覆盖 | PASS，223/228 leaf keys | `test_controller_config_profiles` |
| joint/steer/方向/非负约束 | PASS | `config_validation.json` |
| MZ2501 V1.0 兼容档与 V1.2 语义一致 | PASS | 同上 |
| MZ2603 板端限位 manifest | PASS | Waist1/2/3、Rarm4 等固定断言 |
| 四档 live launch + 参数 manifest | PASS，239 params/profile | `launch_smoke.json` |
| 累计 CTest | PASS，22/22 targets，135 cases | CTest XML |

## 迁移选择

- 保留 `MZ2501_V1.0` 一个发布周期作为兼容档，内容与正式 `MZ2501_V1.2` 完全一致。
- 新增 `MZ2603_V1.0`，使用 09/08 板端同步后的 waist/Rarm4 和高速度关节限位。
- 删除 8 个已无声明/消费方的 legacy YAML keys，避免“文件里写了但运行时不生效”。
- V1.0/V1.2/MZ2603 gripper effort 对齐主干为 `0.015`；V0.5 保持 `1.0`。
- 四档 `odom_topic` 对齐主干最终态 `/LIO/global_vehicle`。
- force 参数尚未加入；MZ2603 当前仍运行 PD。relative 默认保持 false。
- launch 默认仍是兼容档 MZ2501_V1.0；只有阶段 7 力控与阶段 8 发布验收闭环后才单独切换。

## URDF 记录

发现并校验 MZ2603 实机 URDF，SHA-256 为
`bdf74ed74ea132367777cdc83a300ff3e2a66538d780f496ad457107e2ad6d47`。force 所需双臂和腰部
15 joints 全部存在。配置沿主干使用 `Head1_Joint/Head2_Joint`，该 URDF 使用
`Head01_Joint/Head02_Joint`；头部不在 trajectory/force ownership 内，故当前不阻断，但阶段 7
配置验证继续显式报告该差异。
