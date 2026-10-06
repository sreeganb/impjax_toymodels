#!/usr/bin/env python
"""Does the JAX posterior equal IMP's? Score parity on random states.

Draws random states around the shuffled start (rigid-body poses, bead
positions AND psi/sigma), scores each one twice -- the wrapper's JAX
log-likelihood (what every BlackJAX sampler here samples) and IMP's own C++
`evaluate()` after writing the state back into the model -- and plots one
against the other, per restraint group, with the residual underneath.

This is the correctness check that has to come before any speed number:
a fast sampler of the wrong posterior is worth nothing. It also shows the
two known, harmless differences honestly:

  * excluded volume: IMP's JAX export scores all pairs, including pairs
    inside one rigid body, which the C++ skips. Under rigid motion that is
    an exact additive constant (550 on this system), so it cancels in every
    Metropolis ratio and SMC weight; the plot reports it and subtracts it.
  * float32: JAX scores in single precision unless JAX_ENABLE_X64=1.

    python score_parity.py --variant tutorial --output out/parity
"""

import argparse
import json
import os
import sys

import IMP
import IMP.pmi.tools
import jax
import jax.numpy as jnp
import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pdh_system  # noqa: E402
from impjax_toymodels import state_sync, wrapper_impjax  # noqa: E402

TEXT, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
GROUP_COLORS = {"total": "#2a78d6", "crosslinks": "#eb6834", "structure": "#1baf7a"}


def random_states(theta: dict, layout, n: int, rng) -> list:
    """n states spread around theta: 0-15 A moves and psi/sigma across their range."""
    states = []
    for _ in range(n):
        scale = rng.uniform(0, 15)
        trial = {k: np.array(v, copy=True) for k, v in theta.items()}
        trial["translations"] = trial["translations"] + rng.normal(0, scale, trial["translations"].shape)
        trial["bead_coords"] = trial["bead_coords"] + rng.normal(0, scale, trial["bead_coords"].shape)
        if layout.n_nuisances:
            trial["nuisances"] = np.array([rng.uniform(0.5, 30.0) if hi > 1 else rng.uniform(0.02, 0.45)
                                           for hi in layout.nuisances.upper])
        states.append(trial)
    return states


def jax_scores(sf, built, layout, states) -> np.ndarray:
    """-log-likelihood (i.e. the IMP score) of each state via the JAX export."""
    context = wrapper_impjax.build_log_prob(built, sf)
    batched = jax.jit(jax.vmap(context.log_likelihood_fn))
    stacked = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *states)
    return -np.asarray(batched(stacked), dtype=np.float64)


def cpu_scores(sf, built, layout, states) -> np.ndarray:
    values = []
    for state in states:
        state_sync.apply(state, layout, built)
        values.append(sf.evaluate(False))
    return np.array(values)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", choices=pdh_system.VARIANTS, default="tutorial")
    parser.add_argument("--n-states", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    os.makedirs(args.output, exist_ok=True)

    IMP.random_number_generator.seed(args.seed)
    built, likelihood_sf, prior_sf, _ = pdh_system.build_split(variant=args.variant)
    full_sf = IMP.core.RestraintsScoringFunction([IMP.pmi.tools.get_restraint_set(built.model)])
    layout = wrapper_impjax.build_log_prob(built, full_sf).layout
    theta = state_sync.extract(built, layout)
    states = random_states(theta, layout, args.n_states, np.random.default_rng(args.seed))

    groups = {"total": full_sf, "crosslinks": likelihood_sf, "structure": prior_sf}
    results = {}
    for name, sf in groups.items():
        jax_values = jax_scores(sf, built, layout, states)
        cpu_values = cpu_scores(sf, built, layout, states)
        offset = float(np.median(jax_values - cpu_values))
        residual = jax_values - cpu_values - offset
        results[name] = {"cpu": cpu_values, "jax": jax_values, "offset": offset,
                         "max_abs_residual": float(np.max(np.abs(residual))),
                         "max_rel_residual": float(np.max(np.abs(residual) / np.maximum(1.0, np.abs(cpu_values))))}
        print(f"{name:>10}: constant offset {offset:10.3f}, max |residual| "
              f"{results[name]['max_abs_residual']:.3g} (relative {results[name]['max_rel_residual']:.2g})")

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": GRID, "axes.edgecolor": MUTED, "font.size": 11,
                         "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})
    fig, axes = plt.subplots(2, len(groups), figsize=(4.2 * len(groups), 7.2),
                             gridspec_kw={"height_ratios": [3, 1]})
    for column, (name, result) in enumerate(results.items()):
        top, bottom = axes[0, column], axes[1, column]
        cpu, shifted = result["cpu"], result["jax"] - result["offset"]
        top.scatter(cpu, shifted, s=14, color=GROUP_COLORS[name], edgecolor=SURFACE, linewidth=0.5)
        lo, hi = min(cpu.min(), shifted.min()), max(cpu.max(), shifted.max())
        top.plot([lo, hi], [lo, hi], color=MUTED, linewidth=1, linestyle="--")
        if lo > 0:
            top.set_xscale("log")
            top.set_yscale("log")
        top.set_title(f"{name}  (offset {result['offset']:.1f})", loc="left", color=TEXT, fontsize=11)
        top.set_xlabel("IMP C++ score")
        top.set_ylabel("JAX score - constant offset")
        bottom.scatter(cpu, (shifted - cpu) / np.maximum(1.0, np.abs(cpu)), s=10, color=GROUP_COLORS[name])
        bottom.axhline(0, color=MUTED, linewidth=1)
        if lo > 0:
            bottom.set_xscale("log")
        bottom.set_xlabel("IMP C++ score")
        bottom.set_ylabel("relative residual")
    fig.suptitle(f"JAX vs IMP C++ scores, {args.n_states} random states ({args.variant}, "
                 f"IMP {IMP.get_module_version()}, x64={jax.config.jax_enable_x64})",
                 x=0.01, ha="left", color=TEXT)
    fig.tight_layout()
    path = os.path.join(args.output, f"score_parity_{args.variant}.png")
    fig.savefig(path, dpi=200)
    with open(os.path.join(args.output, f"score_parity_{args.variant}.json"), "w") as handle:
        json.dump({k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()}
                   for k, v in results.items()}, handle)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
