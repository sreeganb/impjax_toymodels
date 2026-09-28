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
3. **The IMP C++ reference**: IMP Monte Carlo steps per second on the same
   system with Arthur's movers (one mover per step, incremental scoring) --
   what a single replica-exchange replica does.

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
from impjax_toymodels import proposals, rmh_chains, smc_particles, wrapper_impjax  # noqa: E402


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


def imp_mc_steps_per_second(built, score_function, n_steps: int = 2000) -> float:
    """IMP C++ Monte Carlo with the system's own movers, one mover per step."""
    mc = IMP.core.MonteCarlo(built.model)
    mc.set_scoring_function(score_function)
    mc.set_kt(1.0)
    mc.add_mover(IMP.core.SerialMover(built.dof.get_movers()))
    mc.optimize(100)  # warm-up
    start = time.perf_counter()
    mc.optimize(n_steps)
    return n_steps / (time.perf_counter() - start)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True, help="directory for the JSON report")
    parser.add_argument("--batch-sizes", type=int, nargs="+",
                        default=[1, 4, 16, 64, 256, 1024, 4096, 8192])
    parser.add_argument("--chains", type=int, nargs="+", default=[1, 16, 128, 1024])
    parser.add_argument("--block-steps", type=int, default=500)
    args = parser.parse_args(argv)
    os.makedirs(args.output, exist_ok=True)

    device = jax.devices()[0]
    report = {"platform": device.platform, "device_kind": getattr(device, "device_kind", ""),
              "x64": bool(jax.config.jax_enable_x64), "throughput": [], "chains": []}
    print(f"device: {device.platform} ({report['device_kind']})", flush=True)

    IMP.random_number_generator.seed(1)
    built, score_function, _ = pdh_system.build_system()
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
            warm = rmh_chains.run_chains(key, context.log_prob_fn, starts, proposal,
                                         n_steps=args.block_steps, thin=args.block_steps,
                                         block_size=args.block_steps, verbose=False)
            start = time.perf_counter()
            rmh_chains.run_chains(jax.random.PRNGKey(1), context.log_prob_fn, warm.final_positions,
                                  proposal, n_steps=args.block_steps, thin=args.block_steps,
                                  block_size=args.block_steps, verbose=False)
            seconds = time.perf_counter() - start
            row = {"n_chains": n_chains, "steps": args.block_steps, "seconds": seconds,
                   "chain_steps_per_s": n_chains * args.block_steps / seconds,
                   **monitor.summary(f"chains_{n_chains}"), **device_memory()}
            report["chains"].append(row)
            print(f"{n_chains:>5} chains: {row['chain_steps_per_s']:>12,.0f} chain-steps/s", flush=True)
        report["nvidia_smi_samples"] = monitor.samples

    report["imp_cpp_mc_steps_per_s"] = imp_mc_steps_per_second(built, score_function)
    print(f"IMP C++ MC (one mover/step): {report['imp_cpp_mc_steps_per_s']:,.0f} steps/s", flush=True)

    path = os.path.join(args.output, f"gpu_benchmark_{device.platform}.json")
    with open(path, "w") as handle:
        json.dump(report, handle, indent=1)
    print(f"report: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
