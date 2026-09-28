#!/usr/bin/env python
"""Plot benchmark_gpu.py reports: throughput vs parallel work, per device.

Reads every `gpu_benchmark_<platform>.json` in a directory and writes
`throughput.png`: log-density evaluations per second against batch size
(left) and RMH chain-steps per second against number of chains (right), one
line per device, with IMP's C++ Monte Carlo rate on the same system as a
dashed reference. Where the device lines cross the reference is how much
parallel work a GPU needs before it beats one IMP replica.

    python plot_gpu_benchmark.py out/bench
"""

import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"cpu": "#2a78d6", "gpu": "#eb6834", "cuda": "#eb6834"}
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def main(directory: str) -> int:
    reports = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(directory, "gpu_benchmark_*.json")))]
    if not reports:
        raise SystemExit(f"no gpu_benchmark_*.json in {directory}")
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": GRID, "axes.edgecolor": MUTED, "font.size": 11,
                         "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.4))
    for report in reports:
        name = f"{report['platform']} ({report['device_kind']})"
        color = COLORS.get(report["platform"], MUTED)
        left.plot([r["batch"] for r in report["throughput"]],
                  [r["evals_per_s"] for r in report["throughput"]], "o-", color=color, label=name,
                  linewidth=2, markersize=6)
        right.plot([r["n_chains"] for r in report["chains"]],
                   [r["chain_steps_per_s"] for r in report["chains"]], "o-", color=color, label=name,
                   linewidth=2, markersize=6)
    imp_rate = reports[0].get("imp_cpp_mc_steps_per_s")
    for ax, xlabel, ylabel, title in (
            (left, "states scored together (batch size)", "log-density evaluations / s",
             "Scoring throughput"),
            (right, "independent RMH chains", "chain-steps / s", "On-device RMH throughput")):
        if imp_rate:
            ax.axhline(imp_rate, color=MUTED, linestyle="--", linewidth=1.5,
                       label="IMP C++ MC, 1 replica (one mover/step)")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", color=TEXT)
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    path = os.path.join(directory, "throughput.png")
    fig.savefig(path, dpi=200)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
