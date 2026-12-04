# 阶段 3：MODEL X 舵轮迁移证据

日期：2026-09-18

## 结论

- `ModelXSteerController` 的 7 个专项 UT 全部通过；
- 全量门禁 19/19 CTest targets、122 tests、0 failure；
- V1.0 的 MODEL X → MOTION 4WIS → MODEL X 重入输出与 `de11145` 逐字段完全一致；
- `/body_cmd`、`/cmd_vel`、`/cmd_vel_stamped` 均为 1401 帧，200 Hz；
- 四个 steer 的 position/velocity 最大差异为 0，hub 与 `/cmd_vel` 未被覆盖；
- V0.5 关闭开关后与阶段 2 输出完全一致，可独立回滚。

## 固定输入和环境

| 项目 | 值 |
|---|---|
| 输入 | `model_x.mpcbin` |
| 输入 SHA-256 | `0a231083aebb1708746608e1ead6df424285b287c9ab92e12880615c02658171` |
| 业务 oracle | `br_feature_ut@de11145` |
| candidate runner SHA-256 | `fcabc8729718c8ea1da8a62207462b49506b139043b6e059934256df6ad100bf` |
| harness SHA-256 | `f307e9a95c67e61b9501d138602ca9bdbd1b92c18965c4cfd75b0ddfd5891a4f` |
| 独立 workspace | `/home/echo/workspace/Hotel_dipan/CODE/REAL_Robot/controller_migration_phase3` |

两次 runner 使用不同 `ROS_DOMAIN_ID` 且顺序执行，避免两个 `/clock` 发布者互相干扰。

## 报告

| 门禁 | 结果 | 报告 |
|---|---|---|
| `de11145` → Stage 3 V1.0 typed diff | PASS，`failures=[]`，关键数值误差全 0 | `model_x_de11145_vs_stage3.json` |
| Stage 2 → Stage 3 V0.5 disabled diff | PASS，`failures=[]` | `model_x_disabled_stage2_vs_stage3.json` |
| MODEL/MOTION/MODEL 行为断言 | PASS，1401 帧、5 ms 间隔、hub/cmd_vel 保持 | `tools/check_model_x_output.py` |

## 复现命令

```bash
ctest --test-dir build/mpc_controller -R \
  'test_model_x_steer_controller|test_controller_command_pipeline' \
  --output-on-failure

ctest --test-dir build/mpc_controller --output-on-failure
colcon test-result --test-result-base build/mpc_controller --verbose

python3 tools/check_model_x_output.py \
  /home/echo/workspace/Hotel_dipan/CODE/REAL_Robot/controller_migration_phase3/results/candidate/model_x_transition.mpcout
```

## 删除的测试噪声

初次并行执行两个 offline runner 时，两个进程位于同一 ROS domain，双方 `/clock` 被彼此订阅，
导致发布帧数非确定。该输出已废弃；最终证据使用独立 domain 且顺序执行，oracle 与 candidate
均稳定为 1401 帧。生产逻辑没有因此修改。
