#!/usr/bin/env python
"""Sample the PDH E2/E3 system with this package's BlackJAX samplers.

Same system, same seed -> same shuffled starting structure as
run_imp_rex.py (Arthur's replica exchange), and the same output layout, so
Arthur's analysis (analysis/run_analysis_trajectories.py) runs on every
sampler unchanged:

    <output-dir>/<sampler>/run_<id>/output/stat.0.out     PMI v2, CPU-scored
    <output-dir>/<sampler>/run_<id>/output/rmfs/0.rmf3
    <output-dir>/<sampler>/run_<id>/timing.json          wall/CPU s + device

One `run_<id>` per independent trajectory: id = seed for a single-trajectory
sampler, id = seed * 1000 + chain for `rmh_chains`.

Samplers (--samplers, any combination):

  rmh           one BlackJAX RMH chain driven step-by-step from Python
                (wrapper_impjax.run_sampling) -- the original driver; kept as
                the reference point for what the on-device version buys.
  rmh_chains    --n-chains independent RMH chains, vmapped and scanned on
                device (wrapper_impjax.run_rmh_chains). The GPU-shaped RMH.
  smc_tempered  BlackJAX tempered SMC on a fixed lambda ladder; likelihood =
                crosslink data, prior = connectivity + excluded volume + PMI's
                psi/sigma priors (pdh_system.build_split).
  smc_adaptive  BlackJAX adaptive-tempered SMC (ladder chosen to hold ESS at
                --target-ess), same split.

For SMC the population written to output/ is the FINAL population (the
posterior sample, --n-particles frames); the anneal's best particle per
temperature step goes to anneal/ as a progress trace.

    python run_blackjax.py --samplers rmh_chains smc_adaptive --seed 1 \\
        --output-dir out/
"""

import argparse
import json
import os
import sys

import IMP
import jax

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pdh_system  # noqa: E402
from impjax_toymodels import elapsed_timing, priors, smc_particles, start_timing, wrapper_impjax  # noqa: E402

SAMPLERS = ("rmh", "rmh_chains", "smc_tempered", "smc_adaptive")


def device_info() -> dict:
    """What JAX is running on, recorded with every run's timing."""
    device = jax.devices()[0]
    return {"platform": device.platform, "device_kind": getattr(device, "device_kind", ""),
            "n_devices": jax.device_count(), "x64": bool(jax.config.jax_enable_x64)}


def build(args, split: bool):
    """Build the system from args.seed (fixing the shuffled start)."""
    IMP.random_number_generator.seed(args.seed)
    if split:
        built, likelihood_sf, prior_sf, output_objects = pdh_system.build_split(
            data_dir=args.data_dir, fixed_psi=args.fixed_psi, variant=args.variant)
        # The box only makes p0 proper: at lambda = 0 nothing ties E2 to the
        # fixed E3, so its position would be unbounded. It is not sampled from
        # (that would scatter the linker beads); the start is the built model,
        # relaxed on p0 for --prior-mcmc-steps.
        box = priors.without_sampler(priors.bounding_box(half_width=args.box_half_width))
        return built, likelihood_sf, priors.composite(priors.restraint_prior(prior_sf), box), output_objects
    built, score_function, output_objects = pdh_system.build_system(
        data_dir=args.data_dir, fixed_psi=args.fixed_psi, variant=args.variant)
    return built, score_function, None, output_objects


def run_dir(args, sampler: str, run_id: int) -> str:
    return os.path.join(args.output_dir, sampler, f"run_{run_id}")


def proposal_kwargs(args) -> dict:
    return dict(mode=args.mode, sigma_rotation=args.sigma_rotation,
                sigma_translation=args.sigma_translation, sigma_bead=args.sigma_bead,
                nuisance_step_scale=args.nuisance_step_scale,
                proposal_scheme=args.proposal_scheme)


def run_rmh(args) -> dict:
    built, sf, _, outputs = build(args, split=False)
    directory = run_dir(args, "rmh", args.seed)
    os.makedirs(os.path.join(directory, "output", "rmfs"), exist_ok=True)
    timer = start_timing()
    _, log_probs, acceptance = wrapper_impjax.run_sampling(
        built, sf, jax.random.PRNGKey(args.seed), n_steps=args.n_steps, thin=args.thin,
        rmf_path=os.path.join(directory, "output", "rmfs", "0.rmf3"),
        stat_path=os.path.join(directory, "output", "stats.csv"),
        output_objects=outputs, pmi_stat_path=os.path.join(directory, "output", "stat.0.out"),
        log_path=os.path.join(directory, "run.log"), verbose=not args.quiet,
        **proposal_kwargs(args))
    return {"directories": [directory], "elapsed": elapsed_timing(timer),
            "acceptance": acceptance, "best_log_prob": float(max(log_probs))}


def run_chains(args) -> dict:
    built, sf, _, outputs = build(args, split=False)
    template = os.path.join(args.output_dir, "rmh_chains", "run_{chain}", "output")
    # On a GPU, sample hundreds of chains but write only a few: every written
    # frame goes through IMP on the CPU (RMF3 + a CPU-scored stat line).
    n_written = args.n_chains if args.write_chains is None else min(args.write_chains, args.n_chains)
    ids = [args.seed * 1000 + chain for chain in range(n_written)]
    timer = start_timing()
    # Sample first, write afterwards: time only the sampling itself.
    result = wrapper_impjax.run_rmh_chains(
        built, sf, jax.random.PRNGKey(args.seed), n_chains=args.n_chains, n_steps=args.n_steps,
        thin=args.thin, block_size=args.block_size, verbose=not args.quiet,
        **proposal_kwargs(args))
    elapsed = elapsed_timing(timer)
    context = wrapper_impjax.build_log_prob(built, sf)
    for chain, run_id in enumerate(ids):
        wrapper_impjax.write_chain(template.format(chain=run_id), result, chain, context,
                                   built, outputs)
    steady = result.block_seconds[1:] if len(result.block_seconds) > 1 else result.block_seconds
    return {"directories": [os.path.dirname(template.format(chain=i)) for i in ids],
            "elapsed": elapsed, "acceptance": float(result.acceptance_rate.mean()),
            "best_log_prob": float(result.log_probs.max()),
            "chains_sampled": args.n_chains, "chains_written": n_written,
            "block_seconds": result.block_seconds.tolist(),
            "steady_chain_steps_per_s": float(args.n_chains * args.block_size / steady.mean())}


def run_smc(args, sampler: str) -> dict:
    built, likelihood_sf, prior, outputs = build(args, split=True)
    directory = run_dir(args, sampler, args.seed)
    for sub in ("output/rmfs", "anneal"):
        os.makedirs(os.path.join(directory, sub), exist_ok=True)
    timer = start_timing()
    _, best_scores, lambdas = wrapper_impjax.run_smc_sampling(
        built, likelihood_sf, jax.random.PRNGKey(args.seed),
        variant="tempered" if sampler == "smc_tempered" else "adaptive",
        n_particles=args.n_particles, n_temperature_steps=args.n_temperature_steps,
        n_mcmc_steps=args.n_mcmc_steps, target_ess=args.target_ess, prior=prior,
        prior_mcmc_steps=args.prior_mcmc_steps,
        rmf_path=os.path.join(directory, "anneal", "trace.rmf3"),
        pmi_stat_path=os.path.join(directory, "anneal", "stat.0.out"),
        population_rmf_path=os.path.join(directory, "output", "rmfs", "0.rmf3"),
        population_pmi_stat_path=os.path.join(directory, "output", "stat.0.out"),
        output_objects=outputs, log_path=os.path.join(directory, "run.log"),
        score_batch_size=args.score_batch_size,
        verbose=not args.quiet, **proposal_kwargs(args))
    return {"directories": [directory], "elapsed": elapsed_timing(timer),
            "temperature_steps": len(lambdas) - 1, "best_log_prob": float(best_scores[-1])}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samplers", nargs="+", choices=SAMPLERS, default=["rmh_chains"])
    parser.add_argument("--seed", type=int, default=1, help="starting-structure seed (as run_imp_rex.py)")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--data-dir", default=None, help="override Arthur's data folder")
    parser.add_argument("--variant", choices=pdh_system.VARIANTS, default="tutorial",
                        help="tutorial (modeling.py) or jax_notebook (Arthur's JAX benchmark)")
    parser.add_argument("--fixed-psi", type=float, default=None,
                        help="hold psi at this value instead of sampling it (not Arthur's setup)")
    # Proposal: default to random_scan with IMP-matched step scales (1 of the 16
    # blocks moved per proposal, matching IMP's SerialMover). Use --proposal-scheme
    # joint with smaller sigmas if moving all 56 parameters simultaneously.
    parser.add_argument("--mode", default="all")
    parser.add_argument("--proposal-scheme", choices=("joint", "random_scan"), default="random_scan",
                        help="random_scan (default): one rigid body, bead or nuisance per step, "
                             "IMP-style; joint: every DOF per step")
    parser.add_argument("--sigma-rotation", "--rot-sigma", dest="sigma_rotation",
                        type=float, default=0.2)
    parser.add_argument("--sigma-translation", "--trans-sigma", dest="sigma_translation",
                        type=float, default=2.0)
    parser.add_argument("--sigma-bead", "--bead-sigma", dest="sigma_bead",
                        type=float, default=4.0)
    parser.add_argument("--nuisance-step-scale", type=float, default=1.0,
                        help="times IMP's own nuisance steps (0.5 for sigma, 0.1 for psi)")
    # RMH.
    parser.add_argument("--n-steps", type=int, default=32000)
    parser.add_argument("--thin", type=int, default=160)
    parser.add_argument("--n-chains", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=3200)
    parser.add_argument("--write-chains", type=int, default=None,
                        help="write only the first N chains (default: all); the rest are "
                             "sampled and counted in the throughput but not written")
    # SMC: 160 random_scan steps = 10 full sweeps of the 16 blocks per temperature step.
    parser.add_argument("--n-particles", type=int, default=256)
    parser.add_argument("--n-temperature-steps", type=int, default=50)
    parser.add_argument("--n-mcmc-steps", type=int, default=160)
    parser.add_argument("--target-ess", type=float, default=0.7)
    parser.add_argument("--prior-mcmc-steps", type=int, default=1600,
                        help="RMH steps relaxing the initial population on p0 (all particles at once)")
    parser.add_argument("--score-batch-size", type=int,
                        default=smc_particles.DEFAULT_SCORE_BATCH_SIZE,
                        help="batch size when scoring SMC particle populations on device")
    parser.add_argument("--box-half-width", type=float, default=150.0,
                        help="SMC prior's bounding box (A), centred on the built E2")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    for sampler in args.samplers:
        print(f"--- {sampler} (seed {args.seed}) on {device_info()['platform']} ---", flush=True)
        if sampler == "rmh":
            result = run_rmh(args)
        elif sampler == "rmh_chains":
            result = run_chains(args)
        else:
            result = run_smc(args, sampler)
        elapsed = result.pop("elapsed")
        timing = {"sampler": sampler, "seed": args.seed, "wall_time": elapsed.wall_time,
                  "cpu_time": elapsed.cpu_time, "device": device_info(),
                  "settings": vars(args), **result}
        for directory in timing["directories"]:
            with open(os.path.join(directory, "timing.json"), "w") as handle:
                json.dump(timing, handle, indent=1, default=str)
        print(f"{sampler}: {elapsed.wall_time:.1f}s wall, {elapsed.cpu_time:.1f}s cpu, "
              f"best log-posterior {result['best_log_prob']:.2f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
