"""Redraw the report figures from the published CSV files. Requires Matplotlib and Droid Sans Fallback."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np

from aefd.eval.privileged.stats import load_csv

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


def pairs(folder, label, success=None):
    table = {}
    for r in load_csv(folder / (label + "_paired.csv")):
        if r["track"] != "combined" or r.get("original_success") != success:
            continue
        key = r["baseline"], r["intervention"]
        if key in table:
            raise ValueError(f"Repeated comparison in {label}: {key}")
        table[key] = r
    return table


def interval_panel(fig, x0, title, rows, series, *, step, title_value):
    """One horizontal scale per question. Every datum is an exported paired estimate."""
    fig.text(x0, 0.852, title, fontsize=13.5)
    ax = fig.add_axes([x0 + 0.102, 0.172, 0.294, 0.624])
    y = np.arange(len(rows))
    limits = [-step, step]
    for i in range(len(rows)):
        if i % 2 == 0:
            ax.axhspan(i - 0.49, i + 0.49, facecolor="#F3F7F9", zorder=-1)
    for j, (table, _, color, marker) in enumerate(series):
        for i, (_, a, b) in enumerate(rows):
            if (a, b) not in table and color == TEAL and a.startswith(("fm10", "sd10")):
                continue  # The disjoint sample covers 20k and 30k.
            item = table[a, b]
            pp, lo, hi = [float(item[k]) for k in ("pp", "lo", "hi")]
            limits.extend([lo, hi, pp])
            yy = i + 0.24 * (j - (len(series) - 1) / 2)
            ax.plot([lo, hi], [yy, yy], color=color, lw=1.6, alpha=0.82)
            ax.scatter(pp, yy, color=color, marker=marker, s=31, edgecolors="white", linewidths=0.7, zorder=3)
            if j == len(series) - 1:
                ax.text(
                    1.222,
                    i,
                    f"{pp:+.2f}",
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    ha="right",
                    fontsize=10.2,
                    color=color,
                    fontweight="bold",
                )
    ax.text(1.222, 1.022, title_value, transform=ax.transAxes, ha="right", color=NOTE, fontsize=9)
    left = step * np.floor(min(limits) / step)
    right = step * np.ceil(max(limits) / step)
    for tick in np.arange(left, right + step, step):
        ax.axvline(tick, color=NOTE if tick == 0 else FAINT, lw=1 if tick == 0 else 0.6, zorder=0)
    ax.set_yticks(y, [label for label, _, _ in rows])
    ax.set_xticks(np.arange(left, right + step, step))
    ax.tick_params(axis="x", pad=6)
    ax.tick_params(axis="y", pad=8)
    ax.set(xlim=(left - step * 0.16, right + step * 0.16), ylim=(len(rows) - 0.55, -0.45))


def legend(fig, entries):
    for j, (_, label, color, marker) in enumerate(entries):
        pos = 0.018 + j * 0.245
        symbol = plt.Line2D(
            [pos + 0.005], [0.946], marker=marker, color=color, ms=6, linestyle="none", transform=fig.transFigure
        )
        fig.add_artist(symbol)
        fig.text(pos + 0.018, 0.945, label, color=color, va="center", fontsize=11)
    fig.text(0.974, 0.945, "净变化 · 百分点 ·  95% 任务重采样区间", color=NOTE, ha="right", va="center")


def checkpoints(folder):
    fig = plt.figure(figsize=(12.6, 5.9))
    series = [(pairs(folder, "e1"), "主样本 240 例", BLUE, "o")]
    if (folder / "e1_second_paired.csv").exists():
        series.append((pairs(folder, "e1_second"), "主样本换评测种子", RUST, "^"))
    if (folder / "e1_reserve_paired.csv").exists():
        reserve = pairs(folder, "e1_reserve")
        # Interim four- and six-arm exports omit SD20. Add this series once
        # both checkpoint pairs can be drawn, and require every planned row.
        if ("fm20_p", "sd20_p") in reserve:
            series.append((reserve, "另 474 例", TEAL, "D"))
    legend(fig, series)
    latest = {BLUE: "主样本", RUST: "第二种子", TEAL: "另 474 例"}[series[-1][2]]
    changed_model = [
        (f"{step}k · {label}", f"fm{step}_{v}", f"sd{step}_{v}")
        for v, label in (("p", "扰动图"), ("c", "干净图"))
        for step in ("10", "20", "30")
    ]
    gaps = [
        (f"{model.upper()} · {step}k", f"{model}{step}_p", f"{model}{step}_c")
        for model in ("fm", "sd")
        for step in ("10", "20", "30")
    ]
    interval_panel(fig, 0.018, "A    同一输入 · SD 减 FM", changed_model, series, step=5, title_value=latest)
    interval_panel(fig, 0.52, "B    同一模型 · 干净图减扰动图", gaps, series, step=5, title_value=latest)
    fig.text(
        0.018,
        0.057,
        "保留官方任务描述。相机与传感器按各任务的实例数加权。10k 时蒸馏尚未开始。两次预热已产生不同的权重。",
        color=NOTE,
    )
    fig.savefig(folder / "checkpoints.png", dpi=160)
    plt.close(fig)


def continuations(folder):
    fig = plt.figure(figsize=(12.6, 7.3))
    arms = [
        ("仅第一块", "one"),
        ("从第二块起", "delayed"),
        ("全程换图", "c"),
        ("只换运动", "motion"),
        ("只换夹爪", "grip"),
        ("全程图文", "both"),
        ("加 FM20 视图差", "delta"),
        ("换 FM20 运动", "absolute"),
        ("换 FM20 全部", "fm20"),
    ]
    rows = [(label, "fm30_redraw", "fm20_redraw_c" if k == "fm20" else "fm30_redraw_" + k) for label, k in arms]
    for i, title in enumerate(("A    来自失败轨迹", "B    来自成功对照")):
        first = pairs(folder, "e2", str(i))
        other = pairs(folder, "e2_reserve", str(i))
        series = [(first, "主样本", BLUE, "o"), (other, "追加样本", TEAL, "D")]
        if not i:
            legend(fig, series)
        counts = [group[rows[0][1:]]["n"] for group, *_ in series]
        label = title + f"    ·    {counts[0]} 和 {counts[1]} 个分支"
        interval_panel(fig, 0.018 + 0.502 * i, label, rows, series, step=10, title_value="追加样本")
    fig.text(
        0.018,
        0.061,
        "各组与 FM30 扰动图续跑配对。均使用独立于原轨迹选择的新动作噪声。FM20 的两个运动替换组保留 FM30 的夹爪命令。",
        color=NOTE,
    )
    fig.savefig(folder / "continuations.png", dpi=160)
    plt.close(fig)


def transfer(folder):
    """Direct paired contrasts. The matched failures are a subset of the reserve."""
    fig = plt.figure(figsize=(12.6, 5.9))
    rows = [
        ("自身换图 减 原图", "Redraw", "Own Clean"),
        ("直接替换 减 原图", "Redraw", "Absolute"),
        ("加视图差 减 原图", "Redraw", "Delta"),
        ("加视图差 减 直接替换", "Absolute", "Delta"),
        ("加视图差 减 自身换图", "Own Clean", "Delta"),
    ]
    first = load_csv(folder / "e3_paired.csv")
    reserve = load_csv(folder / "e3_reserve_paired.csv")
    for i, title in enumerate(("A    原轨迹失败", "B    原轨迹成功")):
        series = []
        for table, subset, label, color, marker in (
            (first, "all", "主样本", BLUE, "o"),
            (reserve, "matched", "预留中有配对的失败", RUST, "^"),
            (reserve, "all", "预留样本", TEAL, "D"),
        ):
            if i and subset == "matched":
                continue  # Every successful control already has a match.
            data = {
                (r["baseline"], r["intervention"]): r
                for r in table
                if r["original_success"] == str(i) and r["subset"] == subset
            }
            series.append((data, label, color, marker))
        if not i:
            legend(fig, series)
        counts = "、".join(t[rows[0][1:]]["n"] for t, *_ in series)
        interval_panel(
            fig, 0.018 + 0.502 * i, f"{title}    ·    {counts} 个分支", rows, series, step=10, title_value="预留样本"
        )
    fig.text(
        0.018,
        0.052,
        "每条轨迹两个分支。四组均用 FM30 原图夹爪。直接替换用 FM20 干净图运动。加视图差只借用 FM20 换图时的运动变化。",
        color=NOTE,
    )
    fig.savefig(folder / "e3.png", dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", type=Path, required=True)
    args = p.parse_args()
    style()
    response(args.docs)
    checkpoints(args.docs)
    if (args.docs / "e3_reserve_paired.csv").exists():
        transfer(args.docs)
    if (args.docs / "e2_reserve_paired.csv").exists():
        continuations(args.docs)


if __name__ == "__main__":
    main()
