"""The single pipeline entry point: IMP model -> JAX log-density -> BlackJAX
sampling -> synced-back IMP model.

Per planning.md, this is meant to be the only file a user's own setup script
touches: it ties together dof_layout.py (index bookkeeping), state_sync.py
(the IMP<->JAX bridge, doc/design.tex Section 3-4), proposals.py (SO(3)-
compliant moves, Section 5) and custom_rmh.py (the BlackJAX driving loop,
Section 6/Algorithm 1) -- no sampling algorithm or scoring function is
implemented here, only inputs assembled for BlackJAX and IMP's own JAX
export.
"""

import logging
import os
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from . import (
    custom_rmh,
    dof_layout,
    gpu_io,
    imp_jax_compat,
    logging_config,
    nuisances,
    pmi_stat_io,
    priors,
    proposals,
    proposals_random_scan,
    rmh_chains,
    score_verification,
    smc_adaptive_tempered,
    smc_fixed_schedule,
    smc_particles,
    smc_tempered,
    state_sync,
)

logger = logging.getLogger(__name__)

# Proposal schemes selectable through every entry point's proposal_scheme=...:
#   "joint"        proposals.build_composite -- every DOF moves each step
#   "random_scan"  proposals_random_scan.build_random_scan -- one rigid body,
#                  bead or nuisance per step, IMP-style (allows IMP-sized steps)
PROPOSAL_SCHEMES = ("joint", "random_scan")

# The three SMC variants selectable through run_smc_sampling(variant=...).
SMC_VARIANTS = ("fixed", "tempered", "adaptive")


def build_proposal(layout, sigma_rotation, sigma_translation, sigma_bead, mode="all",
                   nuisance_step_scale=1.0, proposal_scheme="joint"):
    """The symmetric proposal for `proposal_scheme` (see PROPOSAL_SCHEMES)."""
    if proposal_scheme == "joint":
        builder = proposals.build_composite
    elif proposal_scheme == "random_scan":
        builder = proposals_random_scan.build_random_scan
    else:
        raise ValueError(f"Unknown proposal_scheme {proposal_scheme!r}; choose from {PROPOSAL_SCHEMES}")
    return builder(layout, sigma_rotation, sigma_translation, sigma_bead, mode=mode,
                   nuisance_step_scale=nuisance_step_scale)


@dataclass
class WrapperContext:
    """Everything build_log_prob assembles once from a BuiltSystem + scoring function."""

    layout: dof_layout.SystemLayout
    log_prob_fn: Callable[[dict], jnp.ndarray]
    log_likelihood_fn: Callable[[dict], jnp.ndarray]
    log_prior_fn: Callable[[dict], jnp.ndarray]
    initial_theta: dict
    prior: priors.Prior


def build_log_prob(built_system, score_function, prior=None) -> WrapperContext:
    """Build the JAX log-posterior for a BuiltSystem (doc/design.tex Eq. 5).

    Parameters
    ----------
    built_system : system_info.BuiltSystem
    score_function : IMP.core.RestraintsScoringFunction
        Must already have been evaluated at least once so `_get_jax()` has a
        valid exported model. When a restraint-based prior is in use, this
        holds only the *likelihood* restraints -- the prior's restraints live
        in their own scoring function (see priors.restraint_prior).
    prior : None, a `priors.Prior`, or a `priors.PriorFactory`
        The prior p0(theta). Defaults to `priors.flat()` (log p0 = 0), which
        is what this package did before priors became selectable. Choosing an
        informative prior matters most for SMC, whose lambda = 0 distribution
        *is* the prior -- see priors.py.

    Returns
    -------
    A WrapperContext exposing the three densities the samplers need kept
    apart: `log_likelihood_fn` (bare -score, the only term SMC tempers),
    `log_prior_fn` (untempered), and `log_prob_fn` (their sum, the full
    posterior, which is what plain RMH samples).
    """
    # IMP's own JAX export mis-scores or lacks the ISD restraints every PMI
    # crosslink restraint uses (LogWrapper, UniformPrior, JeffreysRestraint);
    # patch them before anything is exported. A no-op once IMP ships its own.
    imp_jax_compat.install()

    layout = dof_layout.build(built_system)
    jax_interface = score_function._get_jax()
    template_model = state_sync.capture_model(jax_interface)
    jax_model = state_sync.make_jax_model_fn(layout, template_model)
    expand = state_sync.make_expansion_fn(layout, template_model["xyz"])
    r = jnp.asarray(template_model["r"])

    def model_fn_for(other_interface):
        """The JAX-model builder for another export over the same IMP model
        (a restraint prior's), which may read different extra arrays."""
        return state_sync.make_jax_model_fn(layout, state_sync.capture_model(other_interface))

    initial_theta = jax.tree_util.tree_map(
        jnp.asarray, state_sync.extract(built_system, layout)
    )
    resolved_prior = priors.resolve(
        prior,
        priors.PriorContext(
            layout=layout,
            expand=expand,
            radii=r,
            initial_theta=initial_theta,
            score_function=score_function,
            model_fn_for=model_fn_for,
        ),
    )
    # The nuisances' IMP bounds are their support, part of the model rather
    # than a modelling choice, so they hold whatever prior the user picked.
    nuisance_support = nuisances.support_log_prob(layout.nuisances)

    def log_likelihood_fn(theta: dict) -> jnp.ndarray:
        """The bare IMP-derived term, -score(theta), with no prior mixed in --
        this is what SMC's tempering formula (log_prior + lambda * log_likelihood)
        needs; run_sampling's plain RMH only ever uses log_prob_fn below."""
        return -jax_interface.score_func(jax_model(theta))

    def log_prior_fn(theta: dict) -> jnp.ndarray:
        return resolved_prior.log_prob(theta) + nuisance_support(theta["nuisances"])

    def log_prob_fn(theta: dict) -> jnp.ndarray:
        return log_likelihood_fn(theta) + log_prior_fn(theta)

    return WrapperContext(
        layout=layout,
        log_prob_fn=log_prob_fn,
        log_likelihood_fn=log_likelihood_fn,
        log_prior_fn=log_prior_fn,
        initial_theta=initial_theta,
        prior=resolved_prior,
    )


def run_sampling(
    built_system,
    score_function,
    rng_key: jax.Array,
    n_steps: int = 1000,
    mode: str = "all",
    sigma_rotation: float = 0.05,
    sigma_translation: float = 1.0,
    sigma_bead: float = 1.0,
    nuisance_step_scale: float = 1.0,
    proposal_scheme: str = "joint",
    prior=None,
    burnin: int = 0,
    thin: int = 1,
    sync_back: bool = True,
    verbose: bool = True,
    rmf_path: Optional[str] = None,
    stat_path: Optional[str] = None,
    log_path: Optional[str] = None,
    debug: bool = False,
    debug_every: int = 50,
    score_comparison_path: Optional[str] = None,
    output_objects=None,
    pmi_stat_path: Optional[str] = None,
) -> Tuple[List[dict], np.ndarray, float]:
    """Run RMH sampling over a BuiltSystem's rigid bodies/beads -- the full
    pipeline: build the log-posterior and proposal, run BlackJAX, and
    (optionally) write out an RMF3 trajectory, a stat file, and a run log.

    This is the single call planning.md asks the wrapper to be: a user's own
    setup script builds a `BuiltSystem` and an
    `IMP.core.RestraintsScoringFunction`, then calls this.

    Parameters
    ----------
    mode : one of the sampling modes in dof_layout.SAMPLING_MODES:
        "rotation", "translation", "rigid", "beads" (the structural modes
        planning.md requires; nuisances held fixed), "nuisances" (only the
        Bayesian nuisance parameters), or "all".
    nuisance_step_scale : multiplies every nuisance's own proposal step
        (taken from IMP's NormalMover for it, see nuisances.py).
    proposal_scheme : "joint" (every DOF moves each step; the default) or
        "random_scan" (one rigid body, bead or nuisance per step, as IMP's
        SerialMover does -- see proposals_random_scan.py). Sigmas are per
        move, so random_scan can use IMP-sized steps.
    prior : the prior p0(theta); see build_log_prob and priors.py. RMH
        samples the full posterior, so the prior simply adds to the target
        here (unlike SMC, where it also defines the lambda = 0 distribution).
    rmf_path : if given, every saved sample is written as an RMF3 frame
        (doc/design.tex Section 7 / gpu_io.py), all at once at the end of
        this call -- true incremental, on-device-buffered flushing every K
        steps is a tracked follow-up, not yet implemented here.
    stat_path : stat-file path for the same run; defaults to
        `rmf_path` with a "_stats.csv" suffix if omitted.
    log_path : if given, this run's log messages (always including a final
        acceptance-rate/timing summary, regardless of `verbose`) are also
        written here, on top of the console.
    sync_back : only meaningful when `rmf_path` is not given. Writing RMF3
        frames necessarily stages each state into the live IMP model (that
        is how IMP's RMF writer works), so when `rmf_path` is given the
        model ends up holding the last written sample's state regardless of
        `sync_back`.
    debug : if set, every `debug_every` steps this recomputes the score at
        the current configuration using IMP's own CPU implementation
        (ground truth) and compares it against the JAX score already used
        for sampling, logging a warning on any mismatch and recording every
        checkpoint to `score_comparison_path` (see score_verification.py).
        Off by default and checked infrequently when on, since a CPU
        `evaluate()` call is comparatively expensive.
    score_comparison_path : CSV path for the debug score comparison;
        required if `debug` is set and neither this nor `log_path` is given
        (defaults to `log_path` with a "_score_comparison.csv" suffix).
    output_objects, pmi_stat_path : if both are given (with `rmf_path`),
        also write a PMI v2 stat file -- the file IMP.pmi's ReplicaExchange
        writes, readable by PMI_analysis unchanged (pmi_stat_io.py). The
        output objects are the system's PMI restraints, as handed to
        ReplicaExchange(output_objects=...).

    Returns
    -------
    positions : list of {"quaternions", "translations", "bead_coords",
        "nuisances"} dicts,
        one per saved (post-burnin, thinned) step.
    log_probs : np.ndarray of log-posterior values at the saved samples.
    acceptance_rate : float
    """
    run_logger = logging_config.configure_logging(log_path=log_path)
    run_logger.info(
        "run_sampling starting: n_steps=%d mode=%s sigma_rotation=%s "
        "sigma_translation=%s sigma_bead=%s burnin=%d thin=%d debug=%s",
        n_steps,
        mode,
        sigma_rotation,
        sigma_translation,
        sigma_bead,
        burnin,
        thin,
        debug,
    )

    context = build_log_prob(built_system, score_function, prior=prior)
    run_logger.info("prior: %s", context.prior.name)
    run_logger.debug(
        "Built log-posterior: %d rigid bodies, %d beads (flat_size=%d)",
        context.layout.n_rigid_bodies,
        context.layout.n_beads,
        context.layout.flat_size,
    )
    proposal_fn = build_proposal(
        context.layout, sigma_rotation, sigma_translation, sigma_bead, mode,
        nuisance_step_scale, proposal_scheme)

    score_writer = None
    step_callback = None
    if debug:
        resolved_comparison_path = score_comparison_path
        if resolved_comparison_path is None:
            if log_path is not None:
                resolved_comparison_path = f"{os.path.splitext(log_path)[0]}_score_comparison.csv"
            else:
                raise ValueError(
                    "debug=True needs score_comparison_path (or log_path, to derive it from)"
                )
        score_writer = score_verification.ScoreComparisonWriter(resolved_comparison_path)
        step_callback = score_verification.make_debug_callback(
            score_writer, context.layout, built_system, score_function, debug_every
        )

    try:
        positions, log_probs, acceptance_rate = custom_rmh.run_custom_proposal_rmh(
            rng_key,
            context.log_prob_fn,
            context.initial_theta,
            proposal_fn,
            n_steps=n_steps,
            burnin=burnin,
            thin=thin,
            verbose=verbose,
            step_callback=step_callback,
            step_callback_every=1,  # make_debug_callback already applies debug_every itself
        )
    finally:
        if score_writer is not None:
            score_writer.close()

    if rmf_path is not None:
        resolved_stat_path = stat_path or f"{os.path.splitext(rmf_path)[0]}_stats.csv"
        pmi_stat = _open_pmi_stat(pmi_stat_path, output_objects, built_system, rmf_path)
        saved_steps = [burnin + k * thin for k in range(len(positions))]
        with gpu_io.TrajectoryWriter(rmf_path, resolved_stat_path, built_system.root_hier,
                                     pmi_stat=pmi_stat) as writer:
            gpu_io.write_block(writer, positions, log_probs, context.layout, built_system,
                               steps=saved_steps)
    elif sync_back and positions:
        state_sync.apply(positions[-1], context.layout, built_system)

    run_logger.info(
        "run_sampling finished: acceptance_rate=%.1f%% samples_saved=%d%s",
        100 * acceptance_rate,
        len(positions),
        f", rmf={rmf_path}" if rmf_path else "",
    )

    return positions, log_probs, acceptance_rate


def run_smc_sampling(
    built_system,
    score_function,
    rng_key: jax.Array,
    variant: str = "fixed",
    n_particles: int = smc_fixed_schedule.DEFAULT_N_PARTICLES,
    n_temperature_steps: int = smc_fixed_schedule.DEFAULT_N_TEMPERATURE_STEPS,
    schedule: str = smc_fixed_schedule.DEFAULT_SCHEDULE,
    n_mcmc_steps: int = smc_fixed_schedule.DEFAULT_N_MCMC_STEPS,
    target_ess: float = smc_adaptive_tempered.DEFAULT_TARGET_ESS,
    max_steps: int = smc_adaptive_tempered.DEFAULT_MAX_STEPS,
    mode: str = "all",
    sigma_rotation: float = 0.05,
    sigma_translation: float = 1.0,
    sigma_bead: float = 1.0,
    nuisance_step_scale: float = 1.0,
    proposal_scheme: str = "joint",
    prior=None,
    sync_back: bool = True,
    verbose: bool = True,
    rmf_path: Optional[str] = None,
    stat_path: Optional[str] = None,
    population_rmf_path: Optional[str] = None,
    log_path: Optional[str] = None,
    debug: bool = False,
    debug_every: int = 1,
    score_comparison_path: Optional[str] = None,
    output_objects=None,
    pmi_stat_path: Optional[str] = None,
    population_pmi_stat_path: Optional[str] = None,
    prior_mcmc_steps: int = 0,
    score_batch_size: Optional[int] = smc_particles.DEFAULT_SCORE_BATCH_SIZE,
) -> Tuple[List[dict], List[float], np.ndarray]:
    """Run SMC over a BuiltSystem -- the SMC counterpart to run_sampling, same
    end-to-end contract (build, sample, optionally write RMF3/stat/log/debug
    output in one call).

    Only the best-scoring particle *per temperature step* is ever written out
    (as one RMF3 frame each, forming a trajectory of the best model's
    progression through the anneal) -- the other `n_particles - 1` particles
    at each step are never persisted.

    Parameters
    ----------
    variant : which of the three SMC samplers to drive, all BlackJAX's:
        "fixed"     smc_fixed_schedule.py over `blackjax.smc.base`: a
                    user-set temperature ladder, mutation closures rebuilt
                    (and retraced) per step. The original, slowest variant.
        "tempered"  smc_tempered.py over `blackjax.smc.tempered`: the same
                    user-set ladder, but the kernel is built and JIT-compiled
                    once with the temperature as a traced argument.
        "adaptive"  smc_adaptive_tempered.py over
                    `blackjax.smc.adaptive_tempered`: the ladder is solved
                    for at each step to hold the effective sample size at
                    `target_ess`, so the run takes the temperature steps it
                    needs rather than a fixed count.
    n_temperature_steps, schedule : the ladder, for "fixed" and "tempered";
        ignored by "adaptive", which chooses its own.
    target_ess, max_steps : for "adaptive" only; ignored by the other two.
    prior : the prior p0(theta); see build_log_prob and priors.py. This
        matters more here than in run_sampling: SMC's lambda = 0
        distribution *is* the prior, so an informative one (connectivity via
        priors.restraint_prior, say) both seeds the population with
        physically plausible structures and holds them plausible through the
        whole anneal. When the prior supplies a sampler, the initial
        population is drawn from it; otherwise it is built by perturbing the
        model as built (see smc_particles.initialize_particles).
    debug_every : "every debug_every temperature steps" (default: every step,
        since there are typically only tens of them).
    population_rmf_path : if given, the *final* particle population -- all
        `n_particles` of them, at lambda = 1 -- is written here as one RMF3
        frame per particle (plus a "_stats.csv" beside it holding each
        particle's log-posterior). This is SMC's actual output: a weighted
        sample from the posterior, and the pool a "best-scoring models"
        analysis should draw from. `rmf_path` alone only holds the anneal's
        best particle per step, which is a progress trace, not a sample.

    output_objects, pmi_stat_path, population_pmi_stat_path : PMI v2 stat
        files (pmi_stat_io.py) for the anneal trace (`rmf_path`, one line per
        temperature step, with its lambda as BlackJAX_Lambda) and for the
        final population (`population_rmf_path`) -- the latter is the file to
        hand PMI_analysis, since the population is SMC's posterior sample.

    Other parameters mirror run_sampling's (mode, sigmas, sync_back,
    rmf_path/stat_path/log_path, debug/score_comparison_path).

    Returns
    -------
    best_thetas : list of theta dicts, one per temperature step (including
        the initial one) -- the best-scoring particle at that step. For
        "adaptive" its length is a result of the run, not an input.
    best_scores : matching list of log-posterior values.
    lambdas : the temperature ladder actually walked.
    """
    if variant not in SMC_VARIANTS:
        raise ValueError(f"Unknown SMC variant {variant!r}; choose from {SMC_VARIANTS}")

    run_logger = logging_config.configure_logging(log_path=log_path)
    run_logger.info(
        "run_smc_sampling starting: variant=%s n_particles=%d n_temperature_steps=%d "
        "schedule=%s n_mcmc_steps=%d target_ess=%.2f mode=%s debug=%s",
        variant,
        n_particles,
        n_temperature_steps,
        schedule,
        n_mcmc_steps,
        target_ess,
        mode,
        debug,
    )

    context = build_log_prob(built_system, score_function, prior=prior)
    run_logger.info("prior: %s", context.prior.name)
    proposal_fn = build_proposal(
        context.layout, sigma_rotation, sigma_translation, sigma_bead, mode,
        nuisance_step_scale, proposal_scheme)

    init_key, run_key = jax.random.split(rng_key)
    initial_particles = smc_particles.initialize_particles(
        init_key, n_particles, context.initial_theta, context.prior, proposal_fn
    )
    if prior_mcmc_steps > 0:
        # fold_in (not a third split) keeps the other keys, hence old runs, unchanged.
        relaxed = rmh_chains.run_chains(
            jax.random.fold_in(rng_key, 7), context.log_prior_fn, initial_particles, proposal_fn,
            n_steps=prior_mcmc_steps, thin=prior_mcmc_steps, block_size=prior_mcmc_steps,
            verbose=False)
        initial_particles = relaxed.final_positions
        run_logger.info("Relaxed the initial population on the prior: %d RMH steps, "
                        "acceptance %.1f%%", prior_mcmc_steps,
                        100 * float(relaxed.acceptance_rate.mean()))

    # Every variant takes the same four densities/populations; only the
    # schedule-control arguments differ. `log_likelihood_fn` is the bare
    # -score term -- passing log_prob_fn here would temper the prior too and
    # double-count it at lambda = 1.
    common = (
        run_key,
        context.log_prior_fn,
        context.log_likelihood_fn,
        context.log_prob_fn,  # full posterior, used only for best-particle reporting
        initial_particles,
        proposal_fn,
    )
    if variant == "fixed":
        state, best_thetas, best_scores, lambdas = smc_fixed_schedule.run_fixed_schedule_smc(
            *common,
            n_temperature_steps=n_temperature_steps,
            schedule=schedule,
            n_mcmc_steps=n_mcmc_steps,
            score_batch_size=score_batch_size,
            verbose=verbose,
        )
    elif variant == "tempered":
        state, best_thetas, best_scores, lambdas = smc_tempered.run_tempered_smc(
            *common,
            n_temperature_steps=n_temperature_steps,
            schedule=schedule,
            n_mcmc_steps=n_mcmc_steps,
            score_batch_size=score_batch_size,
            verbose=verbose,
        )
    else:
        state, best_thetas, best_scores, lambdas = smc_adaptive_tempered.run_adaptive_tempered_smc(
            *common,
            target_ess=target_ess,
            max_steps=max_steps,
            n_mcmc_steps=n_mcmc_steps,
            score_batch_size=score_batch_size,
            verbose=verbose,
        )

    if debug:
        resolved_comparison_path = score_comparison_path
        if resolved_comparison_path is None:
            if log_path is None:
                raise ValueError(
                    "debug=True needs score_comparison_path (or log_path, to derive it from)"
                )
            resolved_comparison_path = f"{os.path.splitext(log_path)[0]}_score_comparison.csv"
        with score_verification.ScoreComparisonWriter(resolved_comparison_path) as score_writer:
            for step, (theta, score) in enumerate(zip(best_thetas, best_scores)):
                if step % debug_every == 0:
                    score_writer.record(step, theta, context.layout, built_system, score_function, score)

    if rmf_path is not None:
        resolved_stat_path = stat_path or f"{os.path.splitext(rmf_path)[0]}_stats.csv"
        pmi_stat = _open_pmi_stat(pmi_stat_path, output_objects, built_system, rmf_path,
                                  extra_fields=("BlackJAX_Lambda",))
        with gpu_io.TrajectoryWriter(rmf_path, resolved_stat_path, built_system.root_hier,
                                     pmi_stat=pmi_stat) as writer:
            gpu_io.write_block(writer, best_thetas, best_scores, context.layout, built_system,
                               extras=[{"BlackJAX_Lambda": float(lam)} for lam in lambdas])
    elif sync_back and best_thetas:
        state_sync.apply(best_thetas[-1], context.layout, built_system)

    if population_rmf_path is not None:
        write_population(population_rmf_path, state.particles, context, built_system,
                         pmi_stat=_open_pmi_stat(population_pmi_stat_path, output_objects,
                                                 built_system, population_rmf_path),
                         score_batch_size=score_batch_size)

    run_logger.info(
        "run_smc_sampling finished: variant=%s, %d temperature steps, best log-post=%.2f%s",
        variant,
        len(lambdas) - 1,
        best_scores[-1],
        f", rmf={rmf_path}" if rmf_path else "",
    )

    return best_thetas, best_scores, lambdas


def run_rmh_chains(
    built_system,
    score_function,
    rng_key: jax.Array,
    n_chains: int = 16,
    n_steps: int = 10000,
    thin: int = 10,
    block_size: int = 1000,
    mode: str = "all",
    sigma_rotation: float = 0.05,
    sigma_translation: float = 1.0,
    sigma_bead: float = 1.0,
    nuisance_step_scale: float = 1.0,
    proposal_scheme: str = "joint",
    prior=None,
    chain_output_dir: Optional[str] = None,
    output_objects=None,
    log_path: Optional[str] = None,
    verbose: bool = True,
) -> rmh_chains.ChainsResult:
    """Run `n_chains` independent RMH chains on device -- the GPU-shaped RMH.

    Same target and proposal as run_sampling, but every chain advances in one
    batched, scanned XLA program with a single host transfer per
    `block_size` steps (rmh_chains.py), instead of one Python iteration and
    one transfer per step. On a GPU this is the difference between a device
    that idles and one that is saturated; on a CPU it still removes the
    per-step Python overhead.

    Chains start from the model as built, each nudged once by the proposal
    so they are distinct (or from the prior, if it can be sampled -- see
    smc_particles.initialize_particles).

    chain_output_dir : if given, a format string with a `{chain}` field; each
        chain's thinned samples are written to `<dir>/rmfs/0.rmf3` with a CSV
        beside it, and -- when `output_objects` are given -- a PMI
        `<dir>/stat.0.out`. With "out/run_{chain}/output" this is exactly the
        layout of independent ReplicaExchange runs, so PMI_analysis and
        sampcon treat each chain as one independent run.

    Returns the rmh_chains.ChainsResult (samples, log-probs, acceptance).
    """
    run_logger = logging_config.configure_logging(log_path=log_path)
    run_logger.info("run_rmh_chains starting: n_chains=%d n_steps=%d thin=%d block_size=%d "
                    "mode=%s device=%s", n_chains, n_steps, thin, block_size, mode,
                    jax.devices()[0].platform)
    context = build_log_prob(built_system, score_function, prior=prior)
    proposal_fn = build_proposal(
        context.layout, sigma_rotation, sigma_translation, sigma_bead, mode,
        nuisance_step_scale, proposal_scheme)
    init_key, run_key = jax.random.split(rng_key)
    starts = smc_particles.initialize_particles(
        init_key, n_chains, context.initial_theta, context.prior, proposal_fn)
    result = rmh_chains.run_chains(run_key, context.log_prob_fn, starts, proposal_fn,
                                   n_steps=n_steps, thin=thin, block_size=block_size,
                                   verbose=verbose)
    if chain_output_dir is not None:
        for chain in range(n_chains):
            write_chain(chain_output_dir.format(chain=chain), result, chain, context,
                        built_system, output_objects)
    run_logger.info("run_rmh_chains finished: mean acceptance %.1f%%, best log-post %.2f",
                    100 * float(result.acceptance_rate.mean()), float(result.log_probs.max()))
    return result


def write_chain(directory: str, result: rmh_chains.ChainsResult, chain: int,
                context: WrapperContext, built_system, output_objects=None) -> None:
    """Write one chain of a run_rmh_chains result in ReplicaExchange's layout."""
    os.makedirs(os.path.join(directory, "rmfs"), exist_ok=True)
    rmf_path = os.path.join(directory, "rmfs", "0.rmf3")
    thetas = [jax.tree_util.tree_map(lambda leaf: leaf[i, chain], result.samples)
              for i in range(result.log_probs.shape[0])]
    pmi_stat = (_open_pmi_stat(os.path.join(directory, "stat.0.out"), output_objects,
                               built_system, rmf_path) if output_objects is not None else None)
    with gpu_io.TrajectoryWriter(rmf_path, os.path.join(directory, "stats.csv"),
                                 built_system.root_hier, pmi_stat=pmi_stat) as writer:
        gpu_io.write_block(writer, thetas, result.log_probs[:, chain], context.layout,
                           built_system, steps=result.saved_steps)


def _open_pmi_stat(pmi_stat_path, output_objects, built_system, rmf_path, extra_fields=()):
    """A PmiStatWriter when both a path and the PMI output objects are given, else None."""
    if pmi_stat_path is None:
        return None
    if output_objects is None:
        raise ValueError("a PMI stat file needs the system's PMI output_objects")
    return pmi_stat_io.PmiStatWriter(pmi_stat_path, output_objects, built_system.model,
                                     rmf_label=rmf_path, extra_fields=extra_fields)


def write_population(rmf_path: str, particles, context: WrapperContext, built_system,
                     pmi_stat=None,
                     score_batch_size: Optional[int] = smc_particles.DEFAULT_SCORE_BATCH_SIZE) -> None:
    """Write every particle of a (final) SMC population as one RMF3 frame each.

    The whole population is scored in one batched device call and pulled to
    host in one transfer (np.asarray on the stacked pytree), then handed to
    gpu_io.write_block as a single block -- the same "one transfer per block"
    boundary the trajectory writers use. Frames are written in particle
    order; the stat file beside the RMF3 records each one's log-posterior.
    """
    scores = np.asarray(
        smc_particles.batched_scorer(context.log_prob_fn, batch_size=score_batch_size)(particles)
    )
    host_particles = jax.tree_util.tree_map(np.asarray, particles)
    thetas = [smc_particles.select_particle(host_particles, index)
              for index in range(smc_particles.particle_count(host_particles))]
    stat_path = f"{os.path.splitext(rmf_path)[0]}_stats.csv"
    with gpu_io.TrajectoryWriter(rmf_path, stat_path, built_system.root_hier,
                                 pmi_stat=pmi_stat) as writer:
        gpu_io.write_block(writer, thetas, scores, context.layout, built_system)
