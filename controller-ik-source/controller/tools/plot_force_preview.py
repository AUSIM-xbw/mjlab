#!/usr/bin/env python3
"""Plot CSVs emitted by the actual C++ interpolation/OSQP demo (no Python solver)."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="Previous C++ run with identical reference/time grid")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    config = json.loads((args.data / "config.json").read_text())
    dt1, dt2 = config["dt1_sec"], config["dt2_sec"]
    vmax, amax = config["max_velocity"], config["max_acceleration"]
    raw = rows(args.data / "execution.csv")
    run = {k: np.array([float(r[k]) for r in raw]) for k in raw[0] if k != "status"}
    snapshots = {}
    for r in rows(args.data / "snapshots.csv"):
        event, seg = int(r["event"]), int(r["segment"])
        snapshots.setdefault(event, {}).setdefault(seg, []).append(
            [float(r["time"]), float(r["q"]), float(r["v"])])
    knots = {}
    for r in rows(args.data / "knots.csv"):
        knots.setdefault(int(r["event"]), []).append([float(r["time"]), float(r["q"])])
    predictions = {}
    for r in rows(args.data / "predictions.csv"):
        predictions.setdefault(int(r["event"]), []).append([float(r[k]) for k in ["time", "q", "v"]])
    colors = ["#16856b", "#2764a5", "#9254b7"]
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.3), sharex=True,
                             gridspec_kw={"height_ratios": [1.5, 1, 1]})
    fig.suptitle(f"连续 IK 注入与加速度 MPC｜dt1 = {dt1*1000:g} ms，dt2 = {dt2*1000:g} ms", fontsize=16, y=.985)
    axes[0].plot(run["time"], run["q_ref"], color=colors[1], label="当前版本的连续参考 q_ref", lw=1.6)
    axes[0].plot(run["time"], run["q_opt"], color="#e77824", label="C++ / OSQP 执行结果 q_opt", lw=1.8)
    all_knots = sorted({tuple(k) for group in knots.values() for k in group})
    axes[0].scatter(*np.array(all_knots).T, s=9, color="#333333", alpha=.4, label="原始 IK 位置点")
    axes[0].set_ylabel("位置 / rad"); axes[0].legend(loc="lower left", ncol=3, fontsize=9)
    axes[1].plot(run["time"], run["v_ref"], color=colors[1], alpha=.6, label="v_ref")
    axes[1].plot(run["time"], run["v_opt"], color="#e77824", label="v_opt")
    for y in [-vmax, vmax]: axes[1].axhline(y, color="#c34444", ls="--", lw=1)
    axes[1].set_ylabel("速度 / rad/s"); axes[1].legend(ncol=2)
    axes[1].text(.01,.91,f"虚线：执行速度上限 ±{vmax:g}；参考本身不受限", transform=axes[1].transAxes, fontsize=9)
    # acceleration belongs to the interval preceding each reported endpoint.
    starts = run["time"] - dt2
    axes[2].step(starts, run["a_cmd"], where="post", color="#e77824")
    for y in [-amax, amax]: axes[2].axhline(y,color="#c34444",ls="--",lw=1)
    axes[2].set_ylabel("加速度 / rad/s²"); axes[2].set_xlabel("参考时间 / s")
    for ax in axes: ax.grid(alpha=.18)
    fig.tight_layout(rect=[0,0,1,.96]); fig.savefig(args.output/"mpc_overlay.png",dpi=170);plt.close(fig)

    chosen = [1, 2, 3, 45, 46, 47]
    fig, axes = plt.subplots(2,3,figsize=(14,7.4))
    fig.suptitle("每次窗口更新：冻结首段不变，重建未来段",fontsize=16)
    for ax,event in zip(axes.flat,chosen):
        current=snapshots[event]; prev=snapshots[event-1]; x0=knots[event][0][0]
        ax.axvspan(0,dt1*1000,color=colors[0],alpha=.09)
        for seg, points in prev.items():
            d=np.array(points); mask=d[:,0]>=x0-1e-12
            ax.plot((d[mask,0]-x0)*1000,d[mask,1],"--",color="#88929c",lw=2)
        for seg, points in current.items():
            d=np.array(points)
            ax.plot((d[:,0]-x0)*1000,d[:,1],color=colors[seg],lw=2.3)
        k=np.array(knots[event]);ax.scatter((k[:,0]-x0)*1000,k[:,1],s=23,color="#202731",zorder=5)
        mask=(run["time"]>=x0)&(run["time"]<=k[-1,0]+1e-10)
        ax.plot((run["time"][mask]-x0)*1000,run["q_opt"][mask],color="#e77824",lw=2)
        pred=np.array(predictions[event])
        ax.plot((pred[:,0]-x0)*1000,pred[:,1],color="#c04452",ls=":",lw=2)
        ax.set_title(f"更新 #{event} · 锚点 {x0:.3f} s");ax.set_xticks([dt1*1000*i for i in range(4)]);ax.set_xlim(0,dt1*3000)
        ax.set_xlabel("相对锚点时间 / ms");ax.set_ylabel("位置 / rad");ax.grid(alpha=.18)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([],[],color="#88929c",ls="--",label="上次版本（重叠部分）"),
        Line2D([],[],color=colors[0],label="冻结段 n→n+1"),Line2D([],[],color=colors[1],label="重建段 n+1→n+2"),
        Line2D([],[],color=colors[2],label="新延伸段 n+2→n+3"),Line2D([],[],color="#e77824",label="实际滚动执行 q_opt"),Line2D([],[],color="#c04452",ls=":",label="当次 MPC 预测 q_opt")],
        loc="lower center",ncol=3,fontsize=10)
    fig.tight_layout(rect=[0,.09,1,.95]);fig.savefig(args.output/"window_updates.png",dpi=170);plt.close(fig)
    metrics = {"events":len(snapshots),"executed_steps":len(raw),
        "solved":sum(r["status"]=="solved" for r in raw),
        "braking":sum(r["status"]=="braking" for r in raw),
        "max_abs_velocity":float(np.max(np.abs(run["v_opt"]))),
        "max_abs_acceleration":float(np.max(np.abs(run["a_cmd"]))),
        "q_tracking_rmse_rad":float(np.sqrt(np.mean((run["q_opt"]-run["q_ref"])**2))),
        "osqp_solve_us_median":float(np.median(run["solve_us"])),
        "osqp_solve_us_p95":float(np.percentile(run["solve_us"],95)),
        "horizon_steps_min":int(min(run["horizon"])),"horizon_steps_max":int(max(run["horizon"]))}
    (args.output/"metrics.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2)+"\n")
    if args.baseline:
        old_config = json.loads((args.baseline/"config.json").read_text())
        old_rows = rows(args.baseline/"execution.csv")
        old = {k: np.array([float(r[k]) for r in old_rows]) for k in old_rows[0] if k != "status"}
        for k in ["time", "q_ref", "v_ref"]:
            if old[k].shape != run[k].shape or not np.array_equal(old[k], run[k]):
                raise ValueError(f"Comparison requires identical {k}")
        old_label = f"原限制 v={old_config['max_velocity']:g}, a={old_config['max_acceleration']:g}"
        new_label = f"新限制 v={vmax:g}, a={amax:g}"
        fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True,
                                 gridspec_kw={"height_ratios": [1.6, 1, 1, 1]})
        fig.suptitle(f"accMPC 限制调整前后｜相同 IK 输入、权重和时间网格\n"
                     f"dt1 = {dt1*1000:g} ms，dt2 = {dt2*1000:g} ms", fontsize=15)
        axes[0].plot(run["time"], run["q_ref"], color="#243447", lw=1.6, label="连续 IK 参考")
        axes[0].plot(old["time"], old["q_opt"], color="#88929c", ls="--", lw=1.7, label=old_label)
        axes[0].plot(run["time"], run["q_opt"], color="#e77824", lw=1.8, label=new_label)
        axes[0].set_ylabel("位置 / rad")
        axes[0].legend(ncol=3, fontsize=9, loc="lower left")
        for result, color, style in [(old, "#88929c", "--"), (run, "#e77824", "-")]:
            axes[1].plot(result["time"], result["q_opt"]-result["q_ref"], color=color, ls=style)
            axes[2].plot(result["time"], result["v_opt"], color=color, ls=style)
            axes[3].step(result["time"]-dt2, result["a_cmd"], where="post", color=color, ls=style)
        axes[1].axhline(0, color="#243447", lw=.7)
        axes[1].set_ylabel("q_opt − q_ref / rad")
        for ax, key in [(axes[2], "max_velocity"), (axes[3], "max_acceleration")]:
            for limits, color in [(old_config, "#88929c"), (config, "#e77824")]:
                for sign in [-1, 1]: ax.axhline(sign*limits[key], color=color, ls=":", lw=.9)
        axes[2].set_ylabel("速度 / rad/s")
        axes[3].set_ylabel("加速度 / rad/s²")
        axes[3].set_xlabel("参考时间 / s（离线理想积分模型）")
        for ax in axes: ax.grid(alpha=.18)
        fig.tight_layout(rect=[0,0,1,.94])
        fig.savefig(args.output/"limits_comparison.png", dpi=170)
        plt.close(fig)
        old_error = old["q_opt"]-old["q_ref"]
        new_error = run["q_opt"]-run["q_ref"]
        old_rmse = float(np.sqrt(np.mean(old_error**2)))
        comparison = {
            "baseline_limits": {k: old_config[k] for k in ["max_velocity", "max_acceleration"]},
            "new_limits": {k: config[k] for k in ["max_velocity", "max_acceleration"]},
            "identical_reference_and_time_grid": True,
            "baseline_rmse_rad": old_rmse,
            "new_rmse_rad": metrics["q_tracking_rmse_rad"],
            "rmse_reduction_percent": 100*(1-metrics["q_tracking_rmse_rad"]/old_rmse) if old_rmse else None,
            "baseline_max_abs_error_rad": float(np.max(np.abs(old_error))),
            "new_max_abs_error_rad": float(np.max(np.abs(new_error))),
            "max_q_opt_change_rad": float(np.max(np.abs(run["q_opt"]-old["q_opt"])))}
        (args.output/"comparison.json").write_text(json.dumps(comparison,ensure_ascii=False,indent=2)+"\n")
    # Self-contained scientific viewer, all events available; no CDN or service.
    data={"snapshots":{str(e):{str(s):p[::5] for s,p in v.items()} for e,v in snapshots.items()},
          "knots":knots,"predictions":predictions,"config":config,"execution":[[float(r[k]) for k in ["time","q_opt","v_opt"]] for r in raw]}
    template=Path(__file__).with_name("force_preview_viewer.html").read_text()
    (args.output/"preview.html").write_text(template.replace("__PREVIEW_DATA__",json.dumps(data,separators=(",",":"))))
    print(json.dumps(metrics,ensure_ascii=False,indent=2))

if __name__=="__main__":main()
