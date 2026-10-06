"""Many BlackJAX RMH chains advanced together, on device, in blocks.

custom_rmh.py drives ONE chain from a Python loop and pulls every step's
state to the host (`float(info.is_accepted)`, `np.array(position)`). That is
fine on a CPU and fatal on a GPU: each step is a few hundred microseconds of
device work followed by a blocking device->host transfer, so the device sits
idle most of the time and one chain never fills it anyway.

This module is the GPU-shaped counterpart:

  * `jax.vmap` over chains -- every chain's `blackjax.rmh(...).step` runs as
    one batched kernel, so the device does n_chains log-density evaluations
    per launch (this is where a GPU wins; see the example's GPU benchmark);
  * `jax.lax.scan` over a *block* of steps -- the whole block is one
    compiled XLA program with no host round trip inside it;
  * one device->host transfer per block, carrying only the thinned samples
    kept from that block (doc/design.tex's GPU-aware IO: "accumulate on
    device, transfer once per K steps"; closes project TODO "true on-device
    incremental IO" for RMH).

Nothing about the sampler is implemented here: each chain step is exactly
`blackjax.rmh(log_prob_fn, proposal_fn).step` (planning.md: never reimplement
samplers). Independent chains are also what BlackJAX's convergence
diagnostics (R-hat, multi-chain ESS) need.
"""

import logging
from dataclasses import dataclass
from typing import Callable, List

import blackjax
import jax
import jax.numpy as jnp
import numpy as np

from .timing import elapsed_timing, start_timing

logger = logging.getLogger(__name__)


@dataclass
class ChainsResult:
    """Output of run_chains, all host-side numpy.

    samples : pytree with leaves (n_saved, n_chains, ...) -- the thinned
        states, in step order.
    log_probs : (n_saved, n_chains) log-density at each saved state.
    saved_steps : (n_saved,) the 0-based step index each saved state followed.
    final_positions : pytree with leaves (n_chains, ...) -- last state of each
        chain (on device), for continuing a run.
    acceptance_rate : (n_chains,) fraction of accepted proposals per chain.
    block_seconds : wall time of each block, device sync included. The first
        block also pays XLA compilation (and so does a shorter last block);
        steady-state throughput is n_chains * block_size / block_seconds[1:].
    """

    samples: dict
    log_probs: np.ndarray
    saved_steps: np.ndarray
    final_positions: dict
    acceptance_rate: np.ndarray
    block_seconds: np.ndarray


def _block_runner(kernel, n_block_steps: int, thin: int):
    """JIT-compiled: advance every chain `n_block_steps` steps, keep every `thin`-th.

    Returns (new states, kept positions, kept log-densities, accepted count).
    The scan is nested -- outer over kept samples, inner over the `thin`
    steps between them -- so only the kept states are ever materialized.
    """
    n_kept = n_block_steps // thin
    batched_step = jax.vmap(kernel.step)

    def inner(carry, key):
        states, accepted = carry
        keys = jax.random.split(key, jax.tree_util.tree_leaves(states.position)[0].shape[0])
        states, info = batched_step(keys, states)
        return (states, accepted + info.is_accepted.astype(jnp.int32)), None

    def outer(carry, key):
        carry, _ = jax.lax.scan(inner, carry, jax.random.split(key, thin))
        states, _ = carry
        return carry, (states.position, states.logdensity)

    @jax.jit
    def run_block(key, states):
        n_chains = jax.tree_util.tree_leaves(states.position)[0].shape[0]
        carry = (states, jnp.zeros(n_chains, dtype=jnp.int32))
        (states, accepted), (positions, logdensities) = jax.lax.scan(
            outer, carry, jax.random.split(key, n_kept))
        return states, positions, logdensities, accepted

    return run_block


def run_chains(
    rng_key: jax.Array,
    log_prob_fn: Callable[[dict], jnp.ndarray],
    initial_positions: dict,
    proposal_fn: Callable[[jax.Array, dict], dict],
    n_steps: int,
    thin: int = 10,
    block_size: int = 1000,
    verbose: bool = True,
) -> ChainsResult:
    """Run independent RMH chains from `initial_positions` (leading axis = chain).

    Parameters
    ----------
    log_prob_fn : single-state log-density (the wrapper's log_prob_fn).
    initial_positions : batched pytree, leaves (n_chains, ...).
    proposal_fn : the SO(3)/nuisance-aware symmetric proposal (proposals.py).
    n_steps : steps per chain; rounded down to a multiple of `thin`.
    thin : keep every `thin`-th state (the only states that leave the device).
    block_size : steps per compiled block, i.e. per host transfer. Larger is
        faster; smaller bounds the device memory holding kept samples,
        (block_size / thin) * n_chains * state size.
    """
    kernel = blackjax.rmh(log_prob_fn, proposal_fn)
    states = jax.vmap(kernel.init)(initial_positions)
    n_chains = int(jax.tree_util.tree_leaves(initial_positions)[0].shape[0])
    block_size = max(thin, (block_size // thin) * thin)
    n_steps = (n_steps // thin) * thin

    runners = {}
    samples: List = []
    log_probs: List[np.ndarray] = []
    accepted_total = np.zeros(n_chains, dtype=np.int64)
    block_seconds: List[float] = []
    timer = start_timing()
    done = 0
    block_keys = jax.random.split(rng_key, max(1, -(-n_steps // block_size)))
    for block_key in block_keys:
        this_block = min(block_size, n_steps - done)
        if this_block <= 0:
            break
        if this_block not in runners:  # the last block may be shorter: one extra compile
            runners[this_block] = _block_runner(kernel, this_block, thin)
        block_start = start_timing()
        states, positions, logdensities, accepted = runners[this_block](block_key, states)
        # The one device->host transfer of this block (np.asarray waits for it).
        samples.append(jax.tree_util.tree_map(np.asarray, positions))
        log_probs.append(np.asarray(logdensities))
        accepted_total += np.asarray(accepted)
        block_seconds.append(elapsed_timing(block_start).wall_time)
        done += this_block
        if verbose:
            logger.info("rmh_chains: %d/%d steps x %d chains | best log-prob %.2f | accept %.1f%%",
                        done, n_steps, n_chains, float(np.max(log_probs[-1][-1])),
                        100.0 * accepted_total.sum() / (done * n_chains))

    elapsed = elapsed_timing(timer)
    acceptance = accepted_total / max(1, done)
    logger.info("rmh_chains finished: %d chains x %d steps in %.2fs wall (%.0f chain-steps/s), "
                "mean acceptance %.1f%%", n_chains, done, elapsed.wall_time,
                n_chains * done / max(elapsed.wall_time, 1e-9), 100.0 * float(acceptance.mean()))
    return ChainsResult(
        samples=jax.tree_util.tree_map(lambda *xs: np.concatenate(xs, axis=0), *samples),
        log_probs=np.concatenate(log_probs, axis=0),
        saved_steps=np.arange(thin, done + 1, thin) - 1,
        final_positions=states.position,
        acceptance_rate=acceptance,
        block_seconds=np.asarray(block_seconds),
    )
