#!/usr/bin/env python3
"""Produce editable, vector-PDF draft figures from the exported CSVs."""

from pathlib import Path
import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent.parent / "outputs" / "paper_data"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "legend.fontsize": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
rows = list(csv.DictReader((HERE / "metrics.csv").open()))


def get(obj, mesh, cost, policy):
    found = [
        r
        for r in rows
        if (r["objective"], r["mesh"], int(r["cost_ns"]), r["policy"])
        == (obj, mesh, cost, policy)
    ]
    return found[0] if found else None


costs = [100, 500, 1000, 5000]
policies = [
    "OMUSA",
    "OSDQC_SHORTEST",
    "OSDQC_MMFT",
    "DEHAINI_SA_FAST",
    "CloudQC",
    "KAUR_COMMON",
]
labels = [
    "OMUSA",
    "OS-DQC Shortest*",
    "OS-DQC MMFT*",
    "Dehaini-SA*",
    "CloudQC*",
    "Kaur*",
]
colors = ["#0072B2", "#E69F00", "#CC79A7", "#D55E00", "#009E73", "#777777"]
fig, axes = plt.subplots(2, 3, figsize=(7.24, 2.95), sharex=True, sharey="row")
for col, mesh in enumerate(["3x3", "4x4", "6x6"]):
    for policy, label, color in zip(policies, labels, colors):
        data = [get("response", mesh, c, policy) for c in costs]
        for row, metric in enumerate(["miss_rate", "completed_fraction"]):
            y = [100 * float(d[metric]) if d else np.nan for d in data]
            axes[row, col].plot(
                range(4),
                y,
                marker="o",
                markersize=3,
                lw=1.6 if policy == "OMUSA" else 1,
                label=label,
                color=color,
                linestyle="-" if policy == "OMUSA" else "--",
            )
    axes[0, col].set_title(mesh.replace("x", r"$\times$"))
    axes[1, col].set_xticks(range(4), ["0.1", "0.5", "1", "5"])
    axes[1, col].set_xlabel(r"Transfer cost ($\mu$s)")
    for row in range(2):
        axes[row, col].set_ylim(0, 100)
        axes[row, col].grid(axis="y", alpha=0.22)
axes[0, 0].set_ylabel("Deadline miss (%)")
axes[1, 0].set_ylabel("Completed (%)")
h, l = axes[0, 2].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04))
fig.subplots_adjust(
    top=0.76, bottom=0.16, left=0.09, right=0.99, hspace=0.27, wspace=0.15
)
fig.savefig(FIG / "response_sweep.pdf")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.0))
for ax, field, title in zip(
    axes, ["miss_rate", "cores_per_job"], ["Deadline miss (%)", "Cores / offered job"]
):
    a = np.array(
        [
            [
                float(
                    get(
                        "response",
                        "6x6",
                        test,
                        "OMUSA" if test == train else f"Model_{train}ns",
                    )[field]
                )
                for test in costs
            ]
            for train in costs
        ]
    )
    if field == "miss_rate":
        a *= 100
    ax.imshow(a, cmap="Blues", aspect="auto")
    for i in range(4):
        for j in range(4):
            ax.text(
                j,
                i,
                f"{a[i,j]:.1f}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if a[i, j] > (a.max() + a.min()) / 2 else "black",
            )
    ax.set_title(title, fontsize=9)
    ax.set_xticks(range(4), [".1", ".5", "1", "5"])
    ax.set_yticks(range(4), [".1", ".5", "1", "5"])
    ax.set_xlabel(r"Test cost ($\mu$s)")
axes[0].set_ylabel(r"Train cost ($\mu$s)")
fig.subplots_adjust(left=0.14, right=0.99, bottom=0.24, top=0.85, wspace=0.42)
fig.savefig(FIG / "cross_cost.pdf")
plt.close(fig)

common = list(csv.DictReader((HERE / "common_completion.csv").open()))
r = next(
    r
    for r in common
    if (r["objective"], r["mesh"], r["cost_ns"], r["baseline"])
    == ("coherence", "4x4", "500", "DEHAINI_SA_FAST")
)
fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.75))
for ax, key, title in zip(
    axes,
    ["execution_duration_ns", "mean_qubit_stall_ns"],
    ["Execution duration", "Mean qubit stall"],
):
    vals = [float(r[f"common_{key}_{who}"]) / 1000 for who in ["omusa", "baseline"]]
    ax.bar([0, 1], vals, color=[colors[0], colors[3]], width=0.6)
    ax.set_xticks([0, 1], ["OMUSA", "SA*"], fontsize=9)
    ax.set_title(title, fontsize=9)
    for x, v in enumerate(vals):
        ax.text(x, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, max(vals) * 1.22)
axes[0].set_ylabel(r"Time ($\mu$s)")
fig.subplots_adjust(left=0.16, right=0.99, bottom=0.20, top=0.82, wspace=0.5)
fig.savefig(FIG / "coherence_common.pdf")
plt.close(fig)

fig, ax = plt.subplots(figsize=(3.5, 1.6))
ax.set_xlim(0, 10)
ax.set_ylim(0, 5)
ax.axis("off")


def box(x, y, w, h, text):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.08",
            facecolor="#edf4f8",
            edgecolor="#416477",
        )
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)


def arrow(a, b):
    ax.annotate("", xy=b, xytext=a, arrowprops={"arrowstyle": "->", "lw": 1})


box(0.1, 3.5, 2.4, 1, "Q-gen circuit\nGate DAG")
box(3.1, 3.5, 3, 1, "Capacity-limited\nsubcircuit DAG")
box(6.7, 3.5, 3.1, 1, "Arrived jobs\nReady subcircuits")
box(3.1, 1.4, 3, 1.2, "PPO policy\nOrder + core")
box(6.7, 1.4, 3.1, 1.2, "Feasible starts\nMesh reservations")
arrow((2.6, 4), (3, 4))
arrow((6.2, 4), (6.6, 4))
arrow((8.2, 3.4), (5.8, 2.7))
arrow((6.2, 2), (6.6, 2))
arrow((8.2, 1.3), (8.2, 0.6))
ax.text(5.4, 0.45, "Completion / drop / retained state", ha="center", fontsize=9)
ax.text(1.3, 1.7, "State\nteleportation\nacross links", ha="center", fontsize=9)
fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
fig.savefig(FIG / "pipeline.pdf")
plt.close(fig)
print(f"Wrote four vector figures to {FIG}; see analysis/FIGURES.md.")
