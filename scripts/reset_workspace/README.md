# MZ2603 · A2 Reset 腰臂工作空间

[三维查看器](waist-ellipse/MZ2603-Waist-Fixed.html) · [冻结参数](waist-ellipse/fixed-parameters.json) · [腰角覆盖](waist-ellipse/waist-coverage.csv) · [Benchmark V2](../benchmark_v2/) · [本轮评测](../../reports/mz2603_benchmark_v2_20261224/)

下载固定版 HTML 后用支持 WebGL 的浏览器直接打开。页面内嵌 P2 的 30 个网格、可达区域及示例构型，可切换视角和左右侧。左右同时显示表示两种单手工况的叠加。

![固定工作空间与 P2 机器人预览](waist-ellipse/preview.png)

## 冻结定义

两侧均以各自 Reset 末端为原点。椭球固定在 `base_link`，正 X 向前、正 Z 向上，横向坐标按左右手镜像，向身体外侧为正。TCP 分别取 `Larm09_link` 和 `Rarm09_link`。两个末端均保持各自 Reset 朝向。非运动手的 TCP 保持复位位置，关节允许随腰补偿。

| 项目 | 参数或实测值 |
| --- | --- |
| 六个半轴 | 前 650、后 330、外 760、内 360、上 510、下 350 mm |
| 腰部采样 | Yaw ±0.5 rad，Pitch 0 至 0.8 rad，Roll 0 |
| 腰角组合 | 0.1 rad 步长的 99 组网格与原有 9 组合并去重，共 107 组 |
| 双臂限制 | 各关节相对 Reset 偏差 ≤106°，A2 的 12 对胶囊最小净距 ≥3 mm |
| 空间采样 | 20 mm 网格，椭球内每侧 61,798 点 |
| 可达并集 | 左手 33,649 点，右手 33,663 点 |
| 已找到可行解的最大 Pitch | 两侧均为 0.5 rad |

[输入方案](waist-ellipse/input.json)保留调参时的导出值。最后一轮将 `follow` 改为 `false` 并扩展腰角，评测以 **fixed-parameters.json 和 waist-masks.npz** 为准。按每个腰角独立求双臂解，在通过约束的构型中取并集。状态码 1 表示该侧运动、另一侧固定时存在可行解，2 至 6 依次为碰撞、净距不足、关节偏差过大、无精确解、固定手无解。未找到解的结论限于这次采样。静态网格不保证两手任意组合、相邻点间路径或控制器实际反馈均可行。

## 使用与复验

从仓库根目录运行。离线查看和校验冻结资产不依赖训练环境。

```bash
(cd scripts/reset_workspace/waist-ellipse && sha256sum -c SHA256SUMS)
```

复现原生验证需要训练机的 A2/P2 环境脚本、已构建的原生执行库、CMake 编译参数、A2 求解器头文件、P2 资产、g++、OpenMP 和 yaml-cpp。可设置 `MZ2603_A2_ENV` 指向已有环境脚本。该脚本提供 `Z`、`pyt` 和 P2 依赖路径。原生文件只写入 `work/`。

```bash
# 只运行 Benchmark 时仅需此步
bash scripts/reset_workspace/build.sh validator

# 重新生成页面时另需 Node.js 和 package.json 指定的依赖
npm install --prefix scripts/reset_workspace --no-package-lock
bash scripts/reset_workspace/build.sh fixed
```

也可用 `JSROOT` 指定已有的 node_modules 目录。重建的固定版和掩码位于 `scripts/reset_workspace/work/waist-ellipse/`，可与冻结版逐文件比较。静态验证器使用 `src/validate-live.cpp` 与 `src/sample.cpp`，采样器入口为 `src/reach.cpp`。训练机已逐字节复核固定参数、掩码、覆盖表、统计和离线页面。

可选的可调版用于独立探索腰角、朝向和另一手条件。它使用较稀的角度采样，导出值不会改变 V2 的冻结配置。

```bash
bash scripts/reset_workspace/build.sh live
bash scripts/reset_workspace/serve.sh
```

在本机访问 `http://127.0.0.1:22603/`。可在工作空间目录中用 `node src/check-fixed.cjs` 检查离线页面，需本机 Chrome 和 Playwright。
