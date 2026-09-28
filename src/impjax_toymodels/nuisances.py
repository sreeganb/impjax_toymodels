"""Bayesian nuisance parameters (IMP.isd.Nuisance) as part of the sampled state.

IMP's Bayesian restraints carry scalar nuisance parameters that are inferred
alongside the structure -- for a crosslinking-MS restraint, the structural
uncertainty sigma and the data-error rate psi. planning.md lists sampling them
as a core aim. They extend the reduced state theta with one more leaf,

    theta["nuisances"] : (P,)   one value per optimized nuisance particle

and reach IMP's JAX-exported score through the JAX model's "nuisance" array
(`get_jax_model()["nuisance"]`, indexed by particle index -- verified against
IMP develop-c881750dcd, see test_nuisances.py), exactly as coordinates reach
it through "xyz".

This module owns everything nuisance-specific, so the rest of the bridge only
threads one extra array through:

  discover(built_system)        which nuisances are sampled, their bounds and
                                 proposal step sizes (a NuisanceLayout)
  extract / apply               IMP model <-> theta["nuisances"]
  support_log_prob(layout)      0 inside every nuisance's IMP bounds, -inf
                                 outside: the parameter's support, not a
                                 modelling prior (PMI adds those as restraints)
  step(key, values, sizes)      symmetric Gaussian random-walk proposal

Detailed balance: the step is an additive Gaussian, symmetric by construction.
Bounds are enforced by the target density being zero outside them (so an
out-of-bounds proposal is simply rejected), NOT by clamping the proposal --
IMP's own NormalMover clamps (Nuisance::set_nuisance saturates at the bound),
which piles probability mass onto the boundary and is not reversible.
"""

from dataclasses import dataclass
from typing import Callable, Tuple

import jax
import jax.numpy as jnp
import numpy as np

import IMP
import IMP.core
import IMP.isd

#: Name of the JAX-model array IMP's ISD restraints read nuisance values from.
JAX_MODEL_KEY = IMP.isd.Nuisance.get_nuisance_key().get_string()

#: Proposal step for a nuisance with no IMP mover to copy one from, as a
#: fraction of its finite bound width (or an absolute 0.1 if unbounded).
DEFAULT_STEP_FRACTION = 0.01


@dataclass(frozen=True)
class NuisanceLayout:
    """Ordered index map for the sampled nuisance particles of one system.

    Attributes
    ----------
    particles : the IMP.Particle of each sampled nuisance, in theta order.
    particle_indexes : (P,) int64, row into the JAX model's "nuisance" array.
    lower, upper : (P,) float64, IMP.isd.Nuisance bounds (the support).
    step_sizes : (P,) float64, standard deviation of the random-walk proposal,
        per nuisance -- sigma (~0.01-100 A) and psi (0.01-0.49) differ by
        orders of magnitude, so one shared step cannot fit both.
    """

    particles: Tuple[IMP.Particle, ...]
    particle_indexes: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    step_sizes: np.ndarray

    @property
    def n_nuisances(self) -> int:
        return int(self.particle_indexes.shape[0])


def _mover_step_sizes(built_system) -> dict:
    """particle index -> sigma of the IMP NormalMover that samples it, if any.

    PMI's `dof.get_nuisances_from_restraint` creates one NormalMover per
    nuisance with a restraint-appropriate step (0.5 for crosslink sigma, 0.1
    for psi); reusing it keeps our proposal on the scale IMP users tuned.
    """
    steps = {}
    dof = getattr(built_system, "dof", None)
    if dof is None:
        return steps
    for mover in dof.get_movers():
        if not isinstance(mover, IMP.core.NormalMover):
            continue
        for particle in mover.get_inputs():
            steps[int(IMP.Particle.get_from(particle).get_index())] = float(mover.get_sigma())
    return steps


def _default_step(lower: float, upper: float) -> float:
    """Fallback step size for a nuisance no IMP mover samples."""
    if np.isfinite(lower) and np.isfinite(upper):
        return DEFAULT_STEP_FRACTION * (upper - lower)
    return 0.1


def discover(built_system) -> NuisanceLayout:
    """Find every *optimized* IMP.isd.Nuisance particle in the model.

    "Optimized" is IMP's own flag for "this nuisance is sampled" -- PMI sets it
    from e.g. `set_psi_is_sampled`/`set_sigma_is_sampled` -- so the choice of
    which nuisances move stays in the user's IMP setup script, where it is
    made for IMP's own samplers too. Ordered by particle index for stability.
    """
    model = built_system.model
    mover_steps = _mover_step_sizes(built_system)
    particles, indexes, lower, upper, steps = [], [], [], [], []
    for index in model.get_particle_indexes():
        if not IMP.isd.Nuisance.get_is_setup(model, index):
            continue
        nuisance = IMP.isd.Nuisance(model, index)
        if not nuisance.get_nuisance_is_optimized():
            continue
        lo, hi = float(nuisance.get_lower()), float(nuisance.get_upper())
        particles.append(model.get_particle(index))
        indexes.append(int(index))
        lower.append(lo)
        upper.append(hi)
        steps.append(mover_steps.get(int(index), _default_step(lo, hi)))
    return NuisanceLayout(
        particles=tuple(particles),
        particle_indexes=np.asarray(indexes, dtype=np.int64),
        lower=np.asarray(lower, dtype=np.float64),
        upper=np.asarray(upper, dtype=np.float64),
        step_sizes=np.asarray(steps, dtype=np.float64),
    )


def extract(layout: NuisanceLayout) -> np.ndarray:
    """Current nuisance values, read out of the live IMP model, in theta order."""
    return np.asarray([IMP.isd.Nuisance(p).get_nuisance() for p in layout.particles], dtype=np.float64)


def apply(values, layout: NuisanceLayout) -> None:
    """Write nuisance values back into the live IMP model."""
    for particle, value in zip(layout.particles, np.asarray(values)):
        IMP.isd.Nuisance(particle).set_nuisance(float(value))


def support_log_prob(layout: NuisanceLayout) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """values -> 0 if every nuisance lies within its IMP bounds, else -inf."""
    lower = jnp.asarray(layout.lower)
    upper = jnp.asarray(layout.upper)

    def log_prob(values: jnp.ndarray) -> jnp.ndarray:
        inside = jnp.all((values >= lower) & (values <= upper))
        return jnp.where(inside, 0.0, -jnp.inf)

    return log_prob


def clip_to_support(values: jnp.ndarray, layout: NuisanceLayout) -> jnp.ndarray:
    """Clamp values into the bounds *for scoring only*.

    An out-of-bounds proposal is rejected through support_log_prob anyway;
    clamping just keeps the likelihood finite on the way (psi > 0.5 would put
    a negative probability into a log and return NaN).
    """
    return jnp.clip(values, jnp.asarray(layout.lower), jnp.asarray(layout.upper))


def step(key: jax.Array, values: jnp.ndarray, step_sizes: jnp.ndarray) -> jnp.ndarray:
    """Symmetric additive-Gaussian proposal, one step size per nuisance."""
    return values + step_sizes * jax.random.normal(key, values.shape)
