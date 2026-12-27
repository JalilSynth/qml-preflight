"""Figures and summary of the study, from the tables in results/."""

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    def value(v):
        try:
            return float(v)
        except ValueError:
            return v or None

    with open(path, encoding="utf-8") as f:
        return [{k: value(v) for k, v in r.items()} for r in csv.DictReader(f)]


def off_by(a, b):
    """How many times larger the largest of two numbers is."""
    return float(np.exp(abs(np.log(a / b))))


def progress(row, key):
    return (row["first"] - row[key]) / (row["first"] - row["last_exact"])


def summary(out="results"):
    out = Path(out)
    acc = read(out / "accuracy.csv")
    z = [
        (r["walk_grad2"] - r["exact_grad2"]) / np.hypot(r["walk_grad2_se"], r["exact_grad2_se"])
        for r in acc
    ]
    cut = [r for r in read(out / "cutoffs.csv") if r["measured"] > 1e-12]
    cz = [
        (r["predicted"] - r["measured"]) / np.hypot(r["predicted_se"], r["measured_se"])
        for r in cut
    ]
    ext = read(out / "extrapolation.csv")
    val = read(out / "validation.csv")
    tenth = [r for r in val if r["last_tenth"] is not None]
    result = {
        "accuracy": {
            "cases": len(z),
            "within_2_errors": int(np.sum(np.abs(z) < 2)),
            "largest_z": float(np.max(np.abs(z))),
        },
        "cutoffs": {
            "cases": len(cz),
            "within_2_errors": int(np.sum(np.abs(cz) < 2)),
            "largest_z": float(np.max(np.abs(cz))),
        },
        "size_12": {
            r["family"]: {
                "walk": off_by(r["walk_grad2"], r["exact_grad2"]),
                "trend": off_by(r["trend_grad2"], r["exact_grad2"]),
            }
            for r in ext
        },
        "training": {
            f: {
                "shots": sorted({int(r["shots"]) for r in val if r["family"] == f}),
                "recommended": float(
                    np.mean([progress(r, "last_recommended") for r in val if r["family"] == f])
                ),
                "tenth": float(
                    np.mean([progress(r, "last_tenth") for r in tenth if r["family"] == f])
                )
                if any(r["family"] == f for r in tenth)
                else None,
            }
            for f in dict.fromkeys(r["family"] for r in val)
        },
    }
    (out / "summary.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


def figures(out="results"):
    out = Path(out)
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130}
    )
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
    acc = read(out / "accuracy.csv")
    colors = {4: "#a5d8ff", 6: "#4dabf7", 8: "#1c7ed6", 10: "#0b4f91"}
    ax = axes[0]
    for n, color in colors.items():
        rows = [r for r in acc if r["n"] == n]
        ax.errorbar(
            [r["exact_grad2"] for r in rows],
            [r["walk_grad2"] for r in rows],
            [2 * r["walk_grad2_se"] for r in rows],
            [2 * r["exact_grad2_se"] for r in rows],
            ls="",
            marker="o",
            ms=4,
            color=color,
            label=f"{n} qubits",
        )
    ax.set_title("Average squared gradient")
    ax.set_xlabel("state vector, random angles")
    ax.set_ylabel("walk over Pauli strings")
    cut = [r for r in read(out / "cutoffs.csv") if r["measured"] > 1e-12 and r["predicted"] > 0]
    ax2 = axes[1]
    ax2.errorbar(
        [r["measured"] for r in cut],
        [r["predicted"] for r in cut],
        [2 * r["predicted_se"] for r in cut],
        [2 * r["measured_se"] for r in cut],
        ls="",
        marker="o",
        ms=4,
        color="#e8590c",
    )
    ax2.set_title("Error of the truncated simulator")
    ax2.set_xlabel("measured squared error")
    ax2.set_ylabel("predicted squared error")
    for a in axes:
        a.set_xscale("log")
        a.set_yscale("log")
        low, high = a.get_xlim()
        a.plot([low, high], [low, high], color="#adb5bd", lw=1, zorder=0)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "accuracy.png")
    plt.close(fig)


def build(out="results"):
    figures(out)
    return summary(out)
