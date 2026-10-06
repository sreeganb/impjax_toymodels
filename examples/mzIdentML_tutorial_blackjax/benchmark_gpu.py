#!/usr/bin/env python
"""Measure what the accelerator actually does for the PDH system's posterior.

Three measurements, each on whatever device JAX is using (run it twice --
`JAX_PLATFORMS=cpu` and `JAX_PLATFORMS=cuda` -- for the CPU/GPU comparison):

1. **Log-density throughput vs batch size.** `jit(vmap(log_prob))` over B
   states, B = 1 ... 8192: evaluations per second, and compile time kept
   separate from run time. This is the ceiling every BlackJAX sampler here
   runs under -- one RMH chain needs B = 1, an SMC population of 1024 or
   1024 RMH chains get B = 1024.
2. **RMH chain-steps per second vs number of chains** through
   rmh_chains.run_chains, the real on-device sampler (one block, after a
   warm-up block that absorbs compilation).
3. **Single-chain references, Arthur's table rows**: IMP C++ Monte Carlo,
   IMP's own JAX Monte Carlo (`MonteCarlo._get_jax_optimizer`, called the way
   PMI's ReplicaExchange calls it -- one call per 10-step frame -- and with
   1000 steps per call), and one BlackJAX RMH chain driven step by step from
   Python (custom_rmh, wrapper_impjax.run_sampling's driver).

Units: every row is "score evaluations per second" -- each Monte Carlo step,
IMP's or BlackJAX's, evaluates the score once. What a step *moves* differs:
an IMP step moves one of the ~15 movers (SerialMover), a BlackJAX RMH step
proposes every degree of freedom at once.

While 1-2 run, a background thread samples `nvidia-smi` (utilization,
memory) every 0.2 s if it exists, and JAX's own device memory statistics are
recorded; everything is written to `<output>/gpu_benchmark_<platform>.json`
and a one-line-per-measurement table is printed.

    JAX_PLATFORMS=cuda python benchmark_gpu.py --output out/bench
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time

import IMP
import IMP.core
import jax
import jax.numpy as jnp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pdh_system  # noqa: E402
from impjax_toymodels import custom_rmh, proposals, rmh_chains, smc_particles, wrapper_impjax  # noqa: E402


class GpuMonitor:
    """Samples nvidia-smi in a background thread; a no-op without one."""

    QUERY = "utilization.gpu,memory.used,memory.total,power.draw"

    def __init__(self, interval: float = 0.2):
        self.interval = interval
        self.available = shutil.which("nvidia-smi") is not None
        self.samples = []
        self._stop = threading.Event()
        self._thread = None
        self.label = "idle"

    def _poll(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", f"--query-gpu={self.QUERY}",
                                      "--format=csv,noheader,nounits", "-i", "0"],
                                     capture_output=True, text=True, timeout=2).stdout.strip()
                util, used, total, power = (float(x) for x in out.split(","))
                self.samples.append({"t": time.time(), "label": self.label, "util": util,
                                     "mem_used_mib": used, "mem_total_mib": total, "power_w": power})
            except Exception:
                pass
            time.sleep(self.interval)

    def __enter__(self):
        if self.available:
            self._thread = threading.Thread(target=self._poll, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def summary(self, label: str) -> dict:
        rows = [s for s in self.samples if s["label"] == label]
        if not rows:
            return {}
        return {"gpu_util_mean": float(np.mean([r["util"] for r in rows])),
                "gpu_util_max": float(np.max([r["util"] for r in rows])),
                "gpu_mem_used_max_mib": float(np.max([r["mem_used_mib"] for r in rows]))}


def device_memory() -> dict:
    """JAX's own allocator statistics for device 0 (None on CPU)."""
    stats = jax.devices()[0].memory_stats()
    if not stats:
        return {}
    return {k: stats[k] for k in ("bytes_in_use", "peak_bytes_in_use", "bytes_limit") if k in stats}


def timed(fn, *args, repeats: int = 5):
    """(first-call seconds incl. compile, mean steady-state seconds)."""
    start = time.perf_counter()
    jax.block_until_ready(fn(*args))
    first = time.perf_counter() - start
    start = time.perf_counter()
    for _ in range(repeats):
        jax.block_until_ready(fn(*args))
    return first, (time.perf_counter() - start) / repeats


def batch_of(theta: dict, n: int, key) -> dict:
    """n distinct states near theta (so no evaluation is trivially cached)."""
    tiled = jax.tree_util.tree_map(lambda leaf: jnp.stack([leaf] * n), theta)
    noise = jax.random.normal(key, tiled["translations"].shape) * 0.5
    return dict(tiled, translations=tiled["translations"] + noise)


def _imp_monte_carlo(built, score_function):
    """IMP Monte Carlo over the system's own movers, one mover per step (as PMI)."""
    mc = IMP.core.MonteCarlo(built.model)
    mc.set_scoring_function(score_function)
    mc.set_kt(1.0)
    mc.add_mover(IMP.core.SerialMover(built.dof.get_movers()))
    return mc


def imp_mc_steps_per_second(built, score_function, n_steps: int = 2000) -> float:
    """IMP C++ Monte Carlo, single chain."""
    mc = _imp_monte_carlo(built, score_function)
    mc.optimize(100)  # warm-up
    start = time.perf_counter()
    mc.optimize(n_steps)
    return n_steps / (time.perf_counter() - start)


def imp_jax_mc_steps_per_second(built, score_function, steps_per_call: int,
                                n_steps: int = 2000) -> float:
    """IMP's own JAX Monte Carlo, single chain, `steps_per_call` steps per device call.

    PMI's ReplicaExchange(use_jax=True) makes one call per frame of
    monte_carlo_steps (10 in Arthur's protocol); a larger value shows what
    batching steps on the device buys. Compilation is excluded.
    """
    mc = _imp_monte_carlo(built, score_function)
    optimizer = mc._get_jax_optimizer(steps_per_call)
    state = optimizer.get_initial_state()
    _, state = optimizer.optimize(state)  # compile
    calls = max(1, n_steps // steps_per_call)
    start = time.perf_counter()
    for _ in range(calls):
        _, state = optimizer.optimize(state)
    return calls * steps_per_call / (time.perf_counter() - start)


def blackjax_fused_single_chain_steps_per_second(context, proposal, n_steps: int = 2000) -> float:
    """One BlackJAX RMH chain, n_steps of `blackjax.rmh(...).step` in one lax.scan.

    The counterpart of Arthur's "fused step": the whole loop is one XLA
    program with no host round trip and no vmap batching overhead.
    """
    import blackjax

    kernel = blackjax.rmh(context.log_prob_fn, proposal)

    @jax.jit
    def run(key, state):
        def body(carry, step_key):
            return kernel.step(step_key, carry)[0], None
        return jax.lax.scan(body, state, jax.random.split(key, n_steps))[0]

    state = kernel.init(context.initial_theta)
    jax.block_until_ready(run(jax.random.PRNGKey(0), state))  # compile
    start = time.perf_counter()
    jax.block_until_ready(run(jax.random.PRNGKey(1), state))
    return n_steps / (time.perf_counter() - start)


def blackjax_single_chain_steps_per_second(context, proposal, n_steps: int = 2000) -> float:
    """One BlackJAX RMH chain, stepped from Python with a host sync per step."""
    custom_rmh.run_custom_proposal_rmh(jax.random.PRNGKey(0), context.log_prob_fn,
                                       context.initial_theta, proposal, n_steps=50,
                                       thin=50, verbose=False)  # compile
    start = time.perf_counter()
    custom_rmh.run_custom_proposal_rmh(jax.random.PRNGKey(1), context.log_prob_fn,
                                       context.initial_theta, proposal, n_steps=n_steps,
                                       thin=n_steps, verbose=False)
    return n_steps / (time.perf_counter() - start)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True, help="directory for the JSON report")
    parser.add_argument("--batch-sizes", type=int, nargs="+",
                        default=[1, 4, 16, 64, 256, 1024, 4096, 8192])
    parser.add_argument("--chains", type=int, nargs="+", default=[1, 16, 128, 1024])
    parser.add_argument("--block-steps", type=int, default=500)
    parser.add_argument("--variant", choices=pdh_system.VARIANTS, default="jax_notebook",
                        help="default: Arthur's JAX benchmark system")
    parser.add_argument("--skip-imp-jax", action="store_true",
                        help="skip IMP's own JAX Monte Carlo rows")
    args = parser.parse_args(argv)
    os.makedirs(args.output, exist_ok=True)

    device = jax.devices()[0]
    report = {"platform": device.platform, "device_kind": getattr(device, "device_kind", ""),
              "x64": bool(jax.config.jax_enable_x64), "variant": args.variant,
              "imp_version": IMP.get_module_version(), "jax_version": jax.__version__,
              "throughput": [], "chains": [], "single_chain": {}}
    print(f"device: {device.platform} ({report['device_kind']})", flush=True)

    IMP.random_number_generator.seed(1)
    built, score_function, _ = pdh_system.build_system(variant=args.variant)
    context = wrapper_impjax.build_log_prob(built, score_function)
    proposal = proposals.build_composite(context.layout, 0.02, 0.3, 0.3, mode="all",
                                         nuisance_step_scale=0.1)
    key = jax.random.PRNGKey(0)

    with GpuMonitor() as monitor:
        batched = jax.jit(jax.vmap(context.log_prob_fn))
        for size in args.batch_sizes:
            try:
                states = batch_of(context.initial_theta, size, key)
                monitor.label = f"batch_{size}"
                first, steady = timed(batched, states)
            except Exception as error:  # e.g. out of device memory at the largest sizes
                print(f"batch {size}: failed ({type(error).__name__})", flush=True)
                break
            row = {"batch": size, "compile_s": first - steady, "seconds": steady,
                   "evals_per_s": size / steady, **monitor.summary(f"batch_{size}"),
                   **device_memory()}
            report["throughput"].append(row)
            print(f"batch {size:>5}: {row['evals_per_s']:>12,.0f} evals/s "
                  f"(compile {row['compile_s']:.1f}s)", flush=True)

        for n_chains in args.chains:
            starts = smc_particles.initialize_particles(
                key, n_chains, context.initial_theta, context.prior, proposal)
            monitor.label = f"chains_{n_chains}"
            # Three equal blocks in one call: the first pays compilation, the
            # other two are steady state (rmh_chains.ChainsResult.block_seconds).
            result = rmh_chains.run_chains(key, context.log_prob_fn, starts, proposal,
                                           n_steps=3 * args.block_steps, thin=args.block_steps,
                                           block_size=args.block_steps, verbose=False)
            seconds = float(np.mean(result.block_seconds[1:]))
            compile_s = float(result.block_seconds[0] - seconds)
            row = {"n_chains": n_chains, "steps": args.block_steps, "seconds": seconds,
                   "compile_s": compile_s, "acceptance": float(result.acceptance_rate.mean()),
                   "chain_steps_per_s": n_chains * args.block_steps / seconds,
                   **monitor.summary(f"chains_{n_chains}"), **device_memory()}
            report["chains"].append(row)
            print(f"{n_chains:>5} chains: {row['chain_steps_per_s']:>12,.0f} chain-steps/s "
                  f"({1e6 * seconds / args.block_steps:.1f} us/step, compile {compile_s:.1f}s)", flush=True)
        report["nvidia_smi_samples"] = monitor.samples

    single = report["single_chain"]
    single["blackjax_rmh_python_loop"] = blackjax_single_chain_steps_per_second(context, proposal)
    single["blackjax_rmh_fused_scan"] = blackjax_fused_single_chain_steps_per_second(context, proposal)
    single["imp_cpp_mc"] = imp_mc_steps_per_second(built, score_function)
    if not args.skip_imp_jax:
        single["imp_jax_mc_10_per_call"] = imp_jax_mc_steps_per_second(built, score_function, 10)
        single["imp_jax_mc_1000_per_call"] = imp_jax_mc_steps_per_second(built, score_function, 1000)
    single["blackjax_rmh_chains_1"] = next(
        (r["chain_steps_per_s"] for r in report["chains"] if r["n_chains"] == 1), None)
    report["imp_cpp_mc_steps_per_s"] = single["imp_cpp_mc"]
    print("single chain (steps/s, us/step):")
    for name, rate in single.items():
        if rate:
            print(f"  {name:<28} {rate:>10,.0f}  {1e6 / rate:>8.1f}", flush=True)

    path = os.path.join(args.output, f"gpu_benchmark_{device.platform}.json")
    with open(path, "w") as handle:
        json.dump(report, handle, indent=1)
    print(f"report: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
