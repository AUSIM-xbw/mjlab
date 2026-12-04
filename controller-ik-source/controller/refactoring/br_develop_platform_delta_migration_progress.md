# br_develop_platform 增量迁移记录

## 范围与提交拓扑

- 当前重构分支：`0918-merged`。
- 既有 UT 迁移的源范围：`9dc57af..1492b8d`，共 49 个可达提交，其中 30 个非 merge 提交。
- UT 迁移的重构起点：`da32cde`。
- `br_develop_platform` 在共同提交 `1492b8d` 之后的业务提交：
  - `3287750 fix: restore MZ2501 V1.0 controller config fallback`
  - `c74035c Add MZ2501 V1.0 force control config`
- `be09af2` 已建立 `0918-merged` 与 `br_develop_platform@6fe5b9b` 的共同祖先关系；该 merge 的树与第一父提交一致，不代表增量功能已迁移。

## 差异判定

`3287750` 只恢复旧工程中的 `MZ2501_V1.0/controller.yaml`。当前重构工程已经有该 profile，
所以不复制旧文件。

`c74035c` 的有效新增是：

1. `forcectrl_processor`：Force effort 公共后处理配置，默认关闭；
2. `viservo.force_control`：双臂 constrained trajectory 参数和 waist passthrough 分组；
3. V1.0 odom 改为 `/LIO/global_vehicle`，当前工程此前已完成，无需重复迁移。

迁移采用“能力子树移植”而非整文件覆盖，保留当前工程的 model-x、舵轮锁定、平滑器、话题和限位等重构结果。

## 实现与测试进度

| 项目 | 状态 | 验证方式 |
|---|---|---|
| MZ2501 V1.0 Force processor 配置 | DONE | 与 `c74035c` 对应 YAML 子树语义相等 |
| MZ2501 V1.0 trajectory Force 配置 | DONE | 与 `c74035c` 对应 YAML 子树语义相等 |
| 默认行为保持 PD / effort off | DONE | 配置 validator 与 profile launch smoke |
| V1.0/V1.2 兼容门禁 | DONE | 除两个明确 Force 子树外要求语义相等 |
| 配置 UT | DONE | `test_force_config`、`test_controller_config_profiles` 通过 |
| Force loader 启动 IT | DONE | V1.0 临时覆盖 backend=force；3 groups、17 owned joints 初始化成功 |
| 四 profile 启动 IT | DONE | 4/4 显式 profile 和默认 profile 通过；MZ2501 V1.0 保持 PD/off |
| 全量回归 | DONE | 33/33 CTest targets，198 tests，0 failures |

最终验证环境为 ROS 2 Jazzy。MZ2603 启动 smoke 使用仓内 `force_test_robot.urdf` 替代设备侧
`/device_info/robot_description.urdf`；该替代只用于本地启动门禁，不改变部署配置。

## 回滚边界

只需移除 `MZ2501_V1.0` 的 `forcectrl_processor`、`viservo.force_control` 两个子树，并恢复配置兼容门禁；
不会影响 UT 已迁入的控制逻辑，也不会影响其他机型 profile。
