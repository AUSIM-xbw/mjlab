# Stage 0 基线证据

## 离线自差分判定

固定兼容基线为 `da32cde`。离线 runner 来自该提交的 `git archive` 临时树，测试 seam 由
`tools/prepare_mpc_offline_overlay.py` 注入，未修改生产源码。

| 场景 | 输入 SHA-256 | 已比较 topic | 判定 | 报告 |
|---|---|---:|---|---|
| DDR | `60596da7ea51c5648b91ffe9e8e64f3fe42e28a8027c39ab854d86530c77d812` | 11 | PASS | `da32cde_ddr_self_report.json` |
| stop | `09e09d50d15a377cdcef067323bbe8a364c6a36ff4a97030ed1c4cdbbc084b3f` | 10 | PASS | `da32cde_stop_self_report.json` |
| real-WB | `7287cde6a304f47af2bab67d5d3b43be23260482cac0c6f4ec3052ceea212db1` | 10 | PASS | `da32cde_real_wb_self_report.json` |
| VISERVO | `ab6c9aba49a402de13ecbb2e818297049d88e1d0749d821bb3a90531da4c84d1` | 8 | PASS | `da32cde_viservo_self_report.json` |
| MODEL X static hold | `285dfad5a0d0a3e9cea98d435a3454aa9481f61fc62184c76f3eb646e417f797` | 10 | PASS | `da32cde_model_x_self_report.json` |
| WB relative | `9e070ec231e535ccd1dee32a49d08e97a1c1e0e96276f94193c041564fd703bd` | 10 | PASS | `da32cde_wb_relative_self_report.json` |
| gripper NaN | `6c285232170fd997aeef9b15e23a3c7afffc261962ce7a39539d852fd470f97b` | 10 | PASS | `da32cde_gripper_nan_self_report.json` |
| Force 输入/调度（非 Force 数值） | `c6413bed1f9fde32285195f919bb8a0a6044dda117e99c7077d6ff9a64fc31ce` | 8 | PASS | `da32cde_force_input_self_report.json` |

八份硬门禁报告均为 `failures: []`，两次运行的逐 topic 帧数一致。原始 `.mpcout` 字节 hash 不同，
但 typed comparator 的语义与数值门禁通过；不能用字节不同代替业务差分判定。

最初的动态 MODEL X 夹具曾出现两种基线自差分：一对仅有 `angular.z` p99
`1.59596e-9 > 1e-9`，另一对因求解相位导致 `Ref_path` 偏移。两份失败报告以
`diagnostic_model_x_dynamic_*.json` 保留。硬门禁夹具随后收窄为静态 WB hold：它仍能在业务 oracle
中触发最终 X 型转向后处理，同时避免让 WB 动态求解相位掩盖待测行为。未放宽 comparator 门限。

Force archive 在 `da32cde` 上的 PASS 只证明 auto-IK/cmd_vel 输入分派和虚拟调度可重复；不证明
Force 数值正确。真正的 Force typed diff 必须使用 `1492b8d`、MZ2603 参数和设备真实 URDF。

## Harness 与执行文件

```text
harness_sha256 = f307e9a95c67e61b9501d138602ca9bdbd1b92c18965c4cfd75b0ddfd5891a4f
runner_sha256  = 37fff26df2cad1e482ec9b1ddac4f0eaa2f6a70553872894f1255603e664ad3a
params_sha256  = 5c67d4ed1b4cf8631479380a36070341aa2198eb2b828ac3341a6ed775e40bc2
force_params_sha256 = 1cbb9b30b6cfb36194f13b045efae5554e84e08b2a3a32cfe24a580290549483
```

Harness 单文件 SHA-256：

```text
mpc_offline_archive.hpp         87d77c76c1c03c99c247d35a28e7d730b7af822de74ff883fab84831ec883b9a
mpc_offline_runner.cpp          35e31062cb63eae194b07421351e7c8cb9170a26c1628a3a122456451d2d0987
prepare_mpc_offline_overlay.py  2963b56d46a32df2293181f60deb3bb9c2f945d51df3db6980be638699e66c6b
```

## 输出与报告 SHA-256

```text
DDR run1    45a032943d70c1a2b5a683ab5b2076bc47ef7c73ef9da8c4d89e5a8109c7acc6
DDR run2    5b87355be8d04c8f090fd229ef1e89d0872cebae88f131dbfc9c4459434284fd
DDR report  48bc1c163e47abce2e2864d755db9f5a3b4afca905587c46981cb09ff3ff1795

stop run1    0cea43d2f581203ed35ddef2e67105fb11b565516bd83de4ffb11b4bd45ca584
stop run2    dcd900c86978c4e344be7b27adba9bf8251129faa1ee683840e00a14f3a3eea1
stop report  39d3c3e4fe0e316f5f9b4e8dd1379f0ec7ed64842109dd7e79ffe53e491f971f

real-WB run1    147b875d7aae5b3e213e233ee0d62fcbdf277c0a7d547dcda9ccfbfd83793d66
real-WB run2    deb47ddc4c9bb7a442268ef94ffc4473b8a92fec37ce57e4290c967ac8325b1b
real-WB report  be6f197b52ac7ab96b8199a315aacd965b034a7d24d6e8dcaa74d30532b1309b
```

原始输出与运行日志保留在：

```text
/tmp/controller_migration_stage0_offline_da32cde_20260918/results
```

`/tmp` 产物不是长期归档；可审阅的 typed JSON 报告已复制到本目录。
