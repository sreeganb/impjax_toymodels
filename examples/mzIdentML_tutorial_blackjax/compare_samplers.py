#!/usr/bin/env python
"""Compare every sampler's output on the PDH system, from the stat files alone.

Reads what run_comparison.sh produced -- `<out>/<sampler>/run_<id>/output/
stat.0.out` (PMI v2, CPU-scored, identical format for every sampler) plus
each run's timing JSON -- and writes a summary table and four figures into
`<out>/comparison/`:

  summary.csv              one row per (sampler, seed): wall/CPU time, device,
                           best and typical Total_Score, psi, sigma, crosslink
                           satisfaction
  score_vs_time.png        best Total_Score found so far vs wall-clock time --
                           the convergence race (log-log)
  score_distribution.png   Total_Score of the models each sampler hands you
                           (second half of each chain / the SMC population)
  nuisances.png            posterior of psi and sigma per sampler
  xl_satisfaction.png      fraction of the 77 crosslinks within 25 A (SDA)

Scores are IMP's CPU scores throughout (pmi_stat_io.py), so replica exchange
and the BlackJAX samplers are on one scale.

Time axis: frames carry no timestamps, so frame k of an N-frame trajectory
spanning a run's wall time T is placed at (k + 1) / N * T -- exact for a
steady sampler, an approximation for SMC (its trace uses the anneal/ file,
one frame per temperature step). Parallel chains each span the whole run.

    python compare_samplers.py out/cpu
"""

import argparse
import ast
import glob
import json
import os
from collections import defaultdict

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

#: Fixed order -> fixed colour: a sampler keeps its hue in every figure
#: (reference categorical palette, slots 1-6, in order).
SAMPLERS = ("imp_rex", "rmh", "rmh_chains", "smc_tempered", "smc_adaptive", "imp_rex_jax")
LABELS = {"imp_rex": "IMP replica exchange (C++)", "rmh": "BlackJAX RMH, 1 chain (Python loop)",
          "rmh_chains": "BlackJAX RMH, on-device chains", "smc_tempered": "BlackJAX tempered SMC",
          "smc_adaptive": "BlackJAX adaptive SMC",
          "imp_rex_jax": "IMP replica exchange (IMP's JAX MC)"}
COLORS = {"imp_rex": "#2a78d6", "rmh": "#eb6834", "rmh_chains": "#1baf7a",
          "smc_tempered": "#eda100", "smc_adaptive": "#e87ba4", "imp_rex_jax": "#008300"}
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SDA_CUTOFF = 25.0

plt.rcParams.update({"axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 11, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
                     "lines.linewidth": 2.0})


def read_stat(path: str):
    """A v2 stat file as {field name: np.array (or list of str)} over frames."""
    with open(path) as handle:
        lines = handle.readlines()
    header = ast.literal_eval(lines[0])
    names = {k: v for k, v in header.items() if not str(k).startswith("STAT2HEADER")}
    rows = [ast.literal_eval(line) for line in lines[1:]]
    columns = {}
    for index, name in names.items():
        values = [row.get(index) for row in rows]
        try:
            columns[name] = np.array([float(v) for v in values])
        except (TypeError, ValueError):
            columns[name] = values
    return columns


def field(columns, prefix):
    """The one column whose name starts with `prefix`."""
    matches = [name for name in columns if name.startswith(prefix)]
    return columns[matches[0]] if matches else None


def xl_satisfaction(columns) -> np.ndarray:
    """Per frame, fraction of crosslinks whose (min) distance is within the SDA cutoff."""
    distances = [v for k, v in columns.items()
                 if k.startswith("CrossLinkingMassSpectrometryRestraint_Distance_")]
    if not distances:
        return None
    return (np.vstack(distances) <= SDA_CUTOFF).mean(axis=0)


def timing_for(run_dir: str) -> dict:
    """The run's timing JSON (run_blackjax.py: timing.json; run_imp_rex.py: timing.0.json)."""
    for name in ("timing.json", "timing.0.json"):
        path = os.path.join(run_dir, name)
        if os.path.exists(path):
            with open(path) as handle:
                return json.load(handle)
    return {}


def collect(out_dir: str):
    """Everything per sampler: list of run records."""
    runs = defaultdict(list)
    for sampler in SAMPLERS:
        for run_dir in sorted(glob.glob(os.path.join(out_dir, sampler, "run_*"))):
            stat = os.path.join(run_dir, "output", "stat.0.out")
            if not os.path.exists(stat):
                continue
            columns = read_stat(stat)
            timing = timing_for(run_dir)
            trace = os.path.join(run_dir, "anneal", "stat.0.out")
            runs[sampler].append({
                "run_dir": run_dir, "columns": columns, "timing": timing,
                "trace": read_stat(trace) if os.path.exists(trace) else None,
                "seed": timing.get("seed", int(os.path.basename(run_dir).split("_")[1]) // 1000),
            })
    return runs


def kept_models(sampler: str, columns):
    """Indices of the frames a user would keep: second half of a chain, whole SMC population."""
    n = len(columns["Total_Score"])
    return np.arange(n) if sampler.startswith("smc") else np.arange(n // 2, n)


def summarize(runs, out_dir: str):
    """summary.csv: one row per sampler and seed (chains of one seed pooled)."""
    rows = []
    for sampler, records in runs.items():
        by_seed = defaultdict(list)
        for record in records:
            by_seed[record["seed"]].append(record)
        for seed, group in sorted(by_seed.items()):
            timing = group[0]["timing"]
            kept = {k: np.concatenate([np.asarray(field(r["columns"], k))[kept_models(sampler, r["columns"])]
                                       for r in group])
                    for k in ("Total_Score", "CrossLinkingMassSpectrometryRestraint_Psi_",
                              "CrossLinkingMassSpectrometryRestraint_Sigma_")}
            satisfaction = np.concatenate([xl_satisfaction(r["columns"])[kept_models(sampler, r["columns"])]
                                           for r in group])
            rows.append({
                "sampler": sampler, "seed": seed, "trajectories": len(group),
                "device": (timing.get("device") or {}).get("platform", "cpu (IMP)"),
                "wall_s": round(timing.get("wall_time", float("nan")), 1),
                "cpu_s": round(timing.get("cpu_time", float("nan")), 1),
                "best_score": round(float(np.min(np.concatenate(
                    [r["columns"]["Total_Score"] for r in group]))), 2),
                "median_kept_score": round(float(np.median(kept["Total_Score"])), 2),
                "psi_mean": round(float(np.mean(kept["CrossLinkingMassSpectrometryRestraint_Psi_"])), 3),
                "sigma_mean": round(float(np.mean(kept["CrossLinkingMassSpectrometryRestraint_Sigma_"])), 2),
                "xl_satisfied_mean": round(float(np.mean(satisfaction)), 3),
            })
    path = os.path.join(out_dir, "summary.csv")
    with open(path, "w") as handle:
        handle.write(",".join(rows[0]) + "\n")
        for row in rows:
            handle.write(",".join(str(v) for v in row.values()) + "\n")
    return rows


def best_so_far_curve(sampler, group):
    """(times, best Total_Score so far) for one seed's trajectories run together."""
    wall = group[0]["timing"].get("wall_time")
    if not wall:
        return None
    points = []
    for record in group:
        columns = record["trace"] if record["trace"] is not None else record["columns"]
        scores = columns["Total_Score"]
        times = (np.arange(len(scores)) + 1) / len(scores) * wall
        points.extend(zip(times, scores))
    points.sort()
    times = np.array([t for t, _ in points])
    best = np.minimum.accumulate(np.array([s for _, s in points]))
    return times, best


def _legend(ax):
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)


def plot_score_vs_time(runs, out_dir):
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for sampler in SAMPLERS:
        by_seed = defaultdict(list)
        for record in runs.get(sampler, []):
            by_seed[record["seed"]].append(record)
        for i, (_, group) in enumerate(sorted(by_seed.items())):
            curve = best_so_far_curve(sampler, group)
            if curve is None:
                continue
            ax.step(*curve, where="post", color=COLORS[sampler],
                    label=LABELS[sampler] if i == 0 else None, alpha=0.9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("wall-clock time (s)")
    ax.set_ylabel("best Total_Score so far (IMP CPU)")
    ax.set_title("Convergence race, one line per seed", color=TEXT, loc="left")
    _legend(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "score_vs_time.png"), dpi=200)
    plt.close(fig)


def plot_distributions(runs, out_dir):
    present = [s for s in SAMPLERS if runs.get(s)]
    specs = [("Total_Score", "Total_Score of kept models", None),
             ("CrossLinkingMassSpectrometryRestraint_Psi_", "psi (data-error rate)", None),
             ("CrossLinkingMassSpectrometryRestraint_Sigma_", "sigma (A)", None)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, (prefix, title, _) in zip(axes, specs):
        data = []
        for sampler in present:
            data.append(np.concatenate([np.asarray(field(r["columns"], prefix))[kept_models(sampler, r["columns"])]
                                        for r in runs[sampler]]))
        parts = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False,
                           medianprops={"color": TEXT, "linewidth": 1.5})
        for patch, sampler in zip(parts["boxes"], present):
            patch.set_facecolor(COLORS[sampler])
            patch.set_edgecolor("#fcfcfb")
        ax.set_xticks(range(1, len(present) + 1))
        ax.set_xticklabels([s.replace("_", "\n") for s in present], fontsize=9)
        ax.set_title(title, color=TEXT, loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "score_distribution.png"), dpi=200)
    plt.close(fig)


def plot_xl_satisfaction(rows, out_dir):
    present = [s for s in SAMPLERS if any(r["sampler"] == s for r in rows)]
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    for i, sampler in enumerate(present):
        values = [r["xl_satisfied_mean"] for r in rows if r["sampler"] == sampler]
        ax.bar(i, np.mean(values), width=0.6, color=COLORS[sampler], label=LABELS[sampler])
        ax.scatter([i] * len(values), values, color=TEXT, s=18, zorder=3)
        ax.text(i, np.mean(values) + 0.01, f"{np.mean(values):.2f}", ha="center", color=TEXT, fontsize=9)
    ax.set_xticks(range(len(present)))
    ax.set_xticklabels([s.replace("_", "\n") for s in present], fontsize=9)
    ax.set_ylabel(f"fraction of 77 crosslinks <= {SDA_CUTOFF:.0f} A")
    ax.set_ylim(0, 1)
    ax.set_title("Crosslink satisfaction of kept models (dots: seeds)", color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "xl_satisfaction.png"), dpi=200)
    plt.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out_dir", help="run_comparison.sh output directory")
    args = parser.parse_args(argv)
    runs = collect(args.out_dir)
    if not runs:
        raise SystemExit(f"no <sampler>/run_*/output/stat.0.out under {args.out_dir}")
    figures = os.path.join(args.out_dir, "comparison")
    os.makedirs(figures, exist_ok=True)
    rows = summarize(runs, figures)
    plot_score_vs_time(runs, figures)
    plot_distributions(runs, figures)
    plot_xl_satisfaction(rows, figures)
    for row in rows:
        print(row)
    print(f"figures and summary.csv in {figures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
