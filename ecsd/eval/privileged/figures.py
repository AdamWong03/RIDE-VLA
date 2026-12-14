"""Redraw the report figures from the published CSV files. Requires Matplotlib and Droid Sans Fallback."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np

from ecsd.eval.privileged.stats import load_csv

mpl.use("Agg")
import matplotlib.pyplot as plt

INK = "#183345"
NOTE = "#445D6F"
FAINT = "#D6E2E7"
BLUE = "#1E659A"
TEAL = "#097965"
RUST = "#A94C20"


def style():
    mpl.rcParams.update(
        {
            "font.family": ["DejaVu Sans", "Droid Sans Fallback"],
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": NOTE,
            "xtick.color": NOTE,
            "ytick.color": INK,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.spines.bottom": False,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def response(folder):
    data = load_csv(folder / "transfer_demo.csv") + load_csv(folder / "transfer_branches.csv")
    shares = {
        r["source"]: float(r["pct"])
        for r in data
        if r["part"] == "front_motion" and r["base"] == "fm30" and r["other"] == "sd30" and r["quantity"] == "common"
    }
    labels = ["示范 · 速度", "示范 · 动作", "分支 · 速度", "分支 · 动作", "分支 · 控制量"]
    x = np.array([shares[k] for k in ("demo_velocity", "demo_action", "fm_path", "normalized", "command")])
    fig = plt.figure(figsize=(12.5, 4.8))
    fig.text(0.018, 0.92, "A   从 FM30 到 SD30 的输出变化", fontsize=14)
    fig.text(0.018, 0.842, "■  两视图平均输出的变化", color=BLUE, fontsize=11)
    fig.text(0.220, 0.842, "■", color=FAINT, fontsize=11)
    fig.text(0.239, 0.842, "视图间的相对变化", color=NOTE, fontsize=11)
    fig.text(0.46, 0.92, "B   不同条件下的运动变化方向", fontsize=14)
    fig.text(0.46, 0.842, "参照为 FM30 从扰动图换到干净图后的运动变化。菱形表示中位数。", color=NOTE, fontsize=10.5)
    a = fig.add_axes([0.113, 0.23, 0.303, 0.54])
    b = fig.add_axes([0.645, 0.23, 0.278, 0.54])
    y = np.arange(len(x))
    a.barh(y, 100, height=0.6, color=FAINT)
    a.barh(y, x, height=0.6, color=BLUE)
    for i, u in enumerate(x):
        a.text(u - 3, i, f"{u:.1f}%", va="center", ha="right", color="white", fontweight="bold")
    a.set_yticks(y, labels)
    a.set(xlim=(0, 100), ylim=(4.5, -0.5))
    a.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    a.tick_params(axis="y", pad=9)
    branches = load_csv(folder / "e2_inner_products.csv")
    probes = ("view_fm30", "view_fm20", "view_sd30", "earlier_fm30", "to_sd30_p")
    names = [
        "同一状态 · 重复估计",
        "同一状态 · FM20 的视图差",
        "同一状态 · SD30 的视图差",
        "同一相机 · 较早时刻的视图差",
        "同一扰动输入 · SD30 减 FM30",
    ]
    b.set(xlim=(-1.05, 1.05), ylim=(4.5, -0.5))
    for x0 in (-1, -0.5, 0, 0.5, 1):
        b.axvline(x0, color=NOTE if x0 == 0 else FAINT, lw=1 if x0 == 0 else 0.6, zorder=0)
    for i, k in enumerate(probes):
        dots = np.array(
            [float(r["split_cos"]) for r in branches if r["probe"] == k and r["track"] == "camera" and r["split_cos"]]
        )
        if len(dots) != (26 if i == 3 else 52):
            raise ValueError("Unexpected camera sample")
        color = TEAL if i < 3 else RUST
        b.scatter(
            dots,
            i + np.random.default_rng(i).uniform(-0.25, 0.25, len(dots)),
            s=10,
            c=color,
            edgecolors="none",
            alpha=0.56,
            zorder=2,
        )
        m = np.median(dots)
        b.scatter(m, i, s=52, c=color, marker="D", linewidths=1, edgecolors="white", zorder=3)
        b.text(1.43, i, f"{m:.3f}", ha="right", va="center", fontweight="bold", color=color)
    b.set_yticks(y, names)
    b.set_xticks([-1, -0.5, 0, 0.5, 1], ["-1", "-0.5", "0", "0.5", "1"])
    b.tick_params(axis="y", pad=9)
    fig.text(0.018, 0.079, "前五步的六维运动。按两视图变化的总平方和分解。", color=NOTE)
    fig.text(0.46, 0.079, "相机子集。每点对应一个状态。跨时刻比较每条轨迹取一对。横轴为余弦。", color=NOTE)
    fig.savefig(folder / "response.png", dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", type=Path, required=True)
    args = p.parse_args()
    style()
    response(args.docs)


if __name__ == "__main__":
    main()
