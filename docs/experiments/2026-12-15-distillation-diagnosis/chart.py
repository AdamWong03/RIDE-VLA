"""Rebuild the frozen-checkpoint comparison figure from the two accompanying tables."""

import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent


def data(name: str) -> list[dict[str, str]]:
    with (HERE / name).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    import matplotlib
    import matplotlib.ticker as mt
    import numpy as np
    from matplotlib.figure import Figure

    phases = data("phase.csv")
    errors = data("geometry.csv")
    ink = "#192E42"
    secondary = "#455F70"
    grid = "#D9E4EA"
    blue = "#1667A5"
    orange = "#B6491C"
    matplotlib.rcParams.update(
        {
            "font.family": ["DejaVu Sans", "Droid Sans Fallback"],
            "font.size": 11,
            "text.color": ink,
            "axes.edgecolor": grid,
            "axes.labelcolor": ink,
            "xtick.color": secondary,
            "ytick.color": secondary,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "axes.axisbelow": True,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
        }
    )
    fig = Figure(figsize=(13.6, 5.7))
    fig.text(0.042, 0.923, "干净输入的优势很早就缩小\uff0c速度一致性的改善也没有稳定传到执行动作", fontsize=19)
    fig.text(0.043, 0.851, "A    |    同一个 EMA 换成干净输入后\uff0c速度误差降低多少", fontsize=13)
    fig.text(0.527, 0.851, "B    |    跨视图分歧之比\uff0c蒸馏组 / 增强 FM 组", fontsize=13)
    # One point per arm and checkpoint. Only the horizontal offsets are for display.
    ax = fig.add_axes([0.073, 0.375, 0.388, 0.402])
    ax.grid(axis="y", color=grid, lw=0.8)
    ax.axhline(0, color=secondary, lw=0.9)
    for arm, color, offset, marker, label in [
        ("sd", orange, -0.56, "o", "加蒸馏"),
        ("fm", blue, 0.56, "s", "增强 FM"),
    ]:
        samples = [r for r in phases if r["metric"] == "view_fraction" and r["group"] == "shared" and r["arm"] == arm]
        steps = np.array([int(r["step"]) for r in samples])
        value, low, high = np.array([[float(r[i]) * 100 for i in ("value", "lo", "hi")] for r in samples]).T
        ax.errorbar(
            steps + offset,
            value,
            yerr=np.stack([value - low, high - value]),
            fmt=marker,
            color=color,
            elinewidth=1.8,
            markersize=7,
            capsize=4,
            lw=1.4,
            label=label,
        )
        for x, y, upper in zip(steps + offset, value, high, strict=True):
            ax.text(
                x + (-0.2 if arm == "sd" else 0.2),
                upper + 1.5,
                format(y, ".1f") + "%",
                ha="right" if arm == "sd" else "left",
                color=color,
            )
    ax.set(xlim=(6.5, 33.5), ylim=(-5, 40), yticks=np.arange(0, 31, 10))
    ax.set_xticks([])
    ax.yaxis.set_major_formatter(mt.PercentFormatter(100, 0))
    ax.legend(loc="upper right", ncol=2, borderpad=0.1, frameon=False, handletextpad=0.3, columnspacing=1.0)
    # The original 10k warmup and 2k linear ramp, scaled to the peak coefficient.
    weight = fig.add_axes([0.073, 0.204, 0.388, 0.115])
    weight.fill_between([6.5, 10, 12, 30], [0, 0, 1, 1], color="#FCE3D6", lw=0)
    weight.plot([6.5, 10, 12, 30], [0, 0, 1, 1], color=orange, lw=2)
    weight.set(xlim=(6.5, 33.5), ylim=(-0.04, 1.15), yticks=[0, 1], yticklabels=["0", "满权重"])
    weight.set_xticks([10, 20, 30], ["10k", "20k", "30k"])
    weight.text(21.5, 0.34, "蒸馏权重", color=orange, ha="center")
    # The ratio of the two D/4 components is also the ratio of the full disagreements D.
    bx = fig.add_axes([0.649, 0.204, 0.302, 0.57])
    bx.set_xscale("log")
    bx.set_xlim(0.42, 5.3)
    bx.set_xticks([0.5, 1, 2, 4], ["0.5\u00d7", "1\u00d7", "2\u00d7", "4\u00d7"])
    bx.xaxis.set_minor_locator(mt.NullLocator())
    bx.grid(axis="x", color=grid, lw=0.8)
    bx.axvline(1, color=secondary, lw=1.3)
    scopes = [
        "v30_all",
        "v30_first5",
        "v30_last5",
        "action_extended_first5",
        "action_extended_first5_continuous",
        "action_extended_first5_gripper",
    ]
    bx.axhline(3.5, color=grid, lw=1)
    ys = np.array([6, 5, 4, 3, 2, 1])
    bx.set_yticks(
        ys,
        [
            "速度 · 全 10 步",
            "速度 · 前 5 步",
            "速度 · 后 5 步",
            "动作 · 前 5 步",
            "动作 · 前 5 步连续量",
            "动作 · 前 5 步夹爪",
        ],
    )
    bx.set_ylim(0.47, 6.6)
    for y, name in zip(ys, scopes, strict=True):
        (row,) = [
            r for r in errors if r["group"] == name and r["level"] == "episode" and r["metric"] == "view_component"
        ]
        value, low, high = [float(row[field]) + 1 for field in ("rel", "rel_lo", "rel_hi")]
        color = blue if high < 1 else orange if low > 1 else secondary
        bx.errorbar(value, y, xerr=[[value - low], [high - value]], fmt="o", capsize=4, ms=7, lw=1.8, color=color)
        bx.text(1.075 * high, y, format(value, ".2f") + "\u00d7", color=color, va="center", fontsize=10)
    fig.text(0.042, 0.08, "A  共用 1,024 行\uff0c10k 时尚未蒸馏。点位横向错开便于读数。", color=secondary, fontsize=10)
    fig.text(
        0.527,
        0.08,
        "B  30k EMA\uff0c速度 2,048 对\uff0c动作 4,096 对。小于 1 表示更一致。",
        color=secondary,
        fontsize=10,
    )
    fig.text(
        0.042,
        0.032,
        "来源为训练缓存上的冻结前向。误差线按源轨迹重采样\uff0c给出 95% 区间。"
        "分歧衡量两种输入下的输出差异\uff0c不能直接解释为闭环成功率。",
        color=secondary,
        fontsize=10,
    )
    fig.savefig(HERE / "phase_and_action.png", dpi=144, facecolor="white")


if __name__ == "__main__":
    # Resolve fonts in a local cache, including on hosts with shared home directories.
    with TemporaryDirectory() as cache:
        os.environ["MPLCONFIGDIR"] = cache
        main()
