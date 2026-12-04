# 阶段 4：累计回归与配置验收证据

日期：2026-09-20  
分支：`0918-merged`  
被测提交：`616ddee`，另含尚未提交的 MZ2603 smoke URDF 上下文关节补全

## 1. 正式构建全量回归

```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash
colcon test --packages-select mpc_controller \
  --event-handlers console_cohesion+ --return-code-on-test-failure
colcon test-result --verbose
```

结果：

- CTest：33/33 targets PASS，0 failure，8.37 s；
- test-result：198 tests，0 errors，0 failures，0 skipped；
- 覆盖消息契约、legacy/piecewise DDR、R1/R2、canonical steer、WB、VISERVO PD/Force、
  MODEL X、Controller inbox/coordinator/state machine 和四份 profile schema。

## 2. 显式 profile 与默认 launch smoke

命令：

```bash
python3 src/controller/tools/smoke_controller_profiles.py \
  --report /tmp/controller_profile_smoke.json \
  --mz2603-urdf src/controller/test/fixtures/force_test_robot.urdf
```

第一次运行时 MZ2501 V0.5/V1.0/V1.2 全部通过，MZ2603 与默认 launch 在初始化阶段拒绝测试
URDF：`URDF missing model context joint: Waist1_Joint`。这是测试夹具未包含 MZ2603 profile 声明的
`Waist1/2/3_Joint`，并非 Controller 运行期回归。补全测试 URDF 的三关节串联上下文后复跑：

| launch | 结果 | 参数数 | 后端/Force |
|---|---:|---:|---|
| MZ2501 V0.5 | PASS | 252 | pd / false |
| MZ2501 V1.0 | PASS | 252 | pd / false |
| MZ2501 V1.2 | PASS | 252 | pd / false |
| MZ2603 V1.0 | PASS | 358 | force / true |
| 默认 launch | PASS | 358 | force / true |

四份 profile 的 odom 均为 `/LIO/global_vehicle`；默认 launch 与 MZ2603 参数 manifest 一致。
MZ2501 manifest SHA-256 为
`6b4f99e707e0b207de397913be481ed041a31c9cae4e34abdb011f718a2df8ba`，MZ2603/default 为
`8dbb5cdb88ea9d23609b2009ad76b0e21cdea2b34cb749d854af7db63f20e746`。

## 3. ASan/UBSan

使用独立的 `build-sanitized`/`install-sanitized`，参数为：

```text
-O1 -g -Wall -fsanitize=address,undefined -fno-omit-frame-pointer
```

instrumented build：PASS。以下纯组件测试在严格
`ASAN_OPTIONS=detect_leaks=0:halt_on_error=1`、
`UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1` 下通过：

- `test_nav_poly_traj_contract`；
- `test_controller_config_profiles`；
- `test_piecewise_trajectory`；
- `test_rotation_reference_filter`；
- `test_pure_rotation_steer_policy`。

三个创建 `rclcpp::Node` 的集成测试首先被系统 Jazzy 预编译库中的
`rcutils_string_map_fini` 报告 `new-delete-type-mismatch`；分配和释放栈均位于
`/opt/ros/jazzy/lib/librcutils.so`/`librcl.so`，尚未进入 Controller 业务代码。仅设置
`new_delete_type_mismatch=0` 屏蔽该外部二进制 ABI 告警后，保留其余 ASan/UBSan 严格检查，结果：

- `test_ddr_piecewise_integration`：PASS；
- `test_recorded_0915_piecewise_execution`：PASS；
- `test_ddr_rotation_output_integration`：PASS；
- 合计 3/3 targets PASS，4.00 s，无其他 sanitizer 报告。

## 4. Coverage 工具链豁免

工程支持 `ENABLE_COVERAGE=ON`，但当前主机没有 `lcov`、`genhtml` 或 `gcovr`，因此本轮不能生成
可信的行/分支覆盖率报告。198 个测试数不作为覆盖率替代。覆盖率门禁保持未关闭，待安装工具后执行：

```bash
colcon build --packages-select mpc_controller \
  --build-base build-coverage --install-base install-coverage \
  --cmake-args -DBUILD_TESTING=ON -DENABLE_COVERAGE=ON
cmake --build build-coverage/mpc_controller --target coverage
```

## 5. 固定输入与工作树保护

- 0915 fixture SHA-256：
  `415afbed251c86de9b8693e0db169ce67c3751287ba0d531c8e99adc7117a8e3`；
- 0917 fixture SHA-256：
  `01915205084d86c5eb79460ff65b780841f07765d841e946de483369a4280bdc`；
- 用户自有 `test/离线CDR差分测试链路说明.md` SHA-256：
  `5c3fffbef3d9244c19ca0a5fbc54d4fc3b66ee329c579a00218aa4f59d7e4723`，未修改、未提交。

## 6. 判定

正式全量回归、四型号配置与默认启动、迁移组件 sanitizer 均通过。阶段 4 暂不关闭的两项是：

1. 阶段 3 仍需 goal-deadzone 最终覆盖路径的独立运行期 IT；
2. 当前主机缺少 coverage 报告工具。

真实 bag、板端 CPU/RSS/deadline 和发布回滚属于阶段 5，不能由本报告替代。

2026-09-21，用户接受上述未执行项并决定停止本轮补充门禁。阶段 3–5 因此记为
`CLOSED_WITH_WAIVER`，而不是 `DONE`；该决定不把未执行项转换为 PASS。未来修改 deadzone/publish
pipeline、修改本次新增组件或进入真实设备发布时，应恢复对应门禁。
