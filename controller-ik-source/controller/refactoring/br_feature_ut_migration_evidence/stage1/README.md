# Stage 1 安全发布与固定输出顺序证据

## 判定

| 门禁 | Oracle | 结果 | 报告 |
|---|---|---|---|
| 全量 CTest | 当前工作树 | PASS，16/16 targets | build CTest XML |
| real-WB typed 累计差分 | `da32cde` | PASS，`failures: []` | `real_wb_da32cde_vs_stage1.json` |
| DDR typed 业务差分 | `de11145` | PASS，`failures: []` | `ddr_de11145_vs_stage1.json` |
| `/body_cmd` strict order | `de11145` | PASS，1401/1401 帧、双方各 1 种顺序 | `ddr_de11145_vs_stage1_strict_order.json` |
| publish call-site 审计 | 当前工作树 | PASS，只有 `safe_publish.h` 内部直接调用 `publish()` | 源码审计 |

三个 offline workspace 使用相同 harness SHA-256
`f307e9a95c67e61b9501d138602ca9bdbd1b92c18965c4cfd75b0ddfd5891a4f`，且拥有独立
`build/install/log`：

```text
da32cde runner  a0841a6a2ee936ced2209aca87767c0c022d6b1ca4d9e3855e078969613f1c6f
stage1 runner   7e258f9ee47339197f46241603fc45e0c26622c2a9b75942b1f72d947deaceac
de11145 runner  89f4ee3d80876ce90a713c7fac582d8bafd5a91df094a10da3d540a3e1be078c
```

## DDR 兼容基线归因

最终 canonical 排序版本相对 `da32cde` 稳定少 1 个 `/mpc/Ref_path` 和
`/mpc/Ref_velocity` 诊断帧；报告为 `diagnostic_ddr_da32cde_vs_stage1.json`。归因矩阵为：

- `da32cde` self：PASS；
- Stage 1 self：PASS；
- Stage 1 暂时去掉排序、只保留 safe-publish 后对 `da32cde`：PASS，报告
  `diagnostic_ddr_da32cde_vs_safe_only.json`；
- 恢复排序后对业务目标 `de11145`：typed 与 strict-order 均 PASS。

结论：差异由 canonical 重排增加的 publish-step 工作跨过旧 DDR 的墙钟求解边界引起，不是
safe-publish 或迁移实现偏差。主干原版每拍构造哈希容器的实现没有照搬；候选实现使用一次性 rank
表和 publish-thread-owned scratch，减少热路径分配。该 1 帧诊断差作为显式兼容 waiver 保留。

## stop 诊断边界

stop 首轮跨版本失败后，`da32cde` self 与 Stage 1 self 均出现 OSQP/轨迹相位差，证明该输入在当前
严格门限下不能稳定归因。两份 self 失败报告均保留：

- `diagnostic_stop_da32cde_self.json`；
- `diagnostic_stop_stage1_self.json`。

它们不替代已通过的 real-WB 累计门禁和 `de11145` DDR 业务门禁。

原始输出和日志位于：

```text
/home/echo/workspace/Hotel_dipan/CODE/REAL_Robot/controller_migration_phase1/results
```
