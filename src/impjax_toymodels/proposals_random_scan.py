"""Random-scan proposal: move ONE block of the state per step, IMP-style.

proposals.build_composite moves every degree of freedom at once (a joint
proposal). Its acceptance rate falls as the dimension grows, so the step
sizes have to shrink with it -- on the 56-parameter mzIdentML PDH system to
0.3 A and 0.02 rad -- and the chain can no longer make the large moves
that carry it between basins (e.g. psi 0.45 -> 0.05 together with a domain
rearrangement). IMP's Monte Carlo does the opposite: a SerialMover moves one
mover per step (one rigid body, one bead, or one nuisance), with large steps
(PMI defaults: 4 A, 0.3 rad, psi 0.1), and on that system it reaches the
data-explained state that the joint proposal never finds.

This module gives BlackJAX that move set. Each call picks one block
uniformly at random among the blocks the sampling mode allows --

    one rigid body   (its rotation AND translation, like IMP's RigidBodyMover)
    one flexible bead
    one nuisance parameter

-- and moves only that block with the same symmetric kernels proposals.py
uses (SO(3) Lie-algebra rotation, additive Gaussian translation,
nuisances.step).

Detailed balance: the proposal is a mixture  q(x -> y) = sum_b w_b q_b(x -> y)
with fixed weights w_b = 1/B that do not depend on the state, and every
component q_b is symmetric, so q is symmetric. `blackjax.rmh` therefore
needs no Hastings correction, exactly as for the joint proposal -- this is a
proposal for BlackJAX's own kernel, not a new sampler.

(IMP's SerialMover cycles through movers in a fixed order rather than at
random; a deterministic cycle is a composition of kernels, not a single
symmetric proposal, so the random scan is the variant that fits a
`blackjax.rmh` step.)
"""

import jax
import jax.numpy as jnp

from . import nuisances
from .dof_layout import SystemLayout, mode_mask
from .proposals import ProposalFn, rotation_step, translation_step


def block_counts(layout: SystemLayout, mode: str = "all"):
    """(rigid bodies, beads, nuisances) that can be picked under `mode`."""
    mask = mode_mask(mode)
    n_rigid = layout.n_rigid_bodies if (mask.rotate_rigid or mask.translate_rigid) else 0
    n_beads = layout.n_beads if mask.translate_beads else 0
    n_nuisances = layout.n_nuisances if mask.move_nuisances else 0
    return n_rigid, n_beads, n_nuisances


#: Order of the per-block-type log step-scale vector a scaled proposal takes.
SCALE_GROUPS = ("rotation", "translation", "bead", "nuisance")


def build_scaled_random_scan(
    layout: SystemLayout,
    sigma_rotation: float,
    sigma_translation: float,
    sigma_bead: float,
    mode: str = "all",
    nuisance_step_scale: float = 1.0,
):
    """The random-scan proposal with its step sizes scaled at call time.

    Returns `proposal(key, theta, log_scales)`, where `log_scales` has one
    entry per SCALE_GROUPS entry and multiplies that group's base step by
    exp(log_scales[i]). This is what lets an SMC sampler tune the inner
    kernel per particle (blackjax.smc.inner_kernel_tuning / pretuning): the
    scales are held fixed for a whole mutation sweep, so each step is still a
    symmetric proposal and plain Metropolis stays exact.
    """
    mask = mode_mask(mode)
    n_rigid, n_beads, n_nuisances = block_counts(layout, mode)
    n_blocks = n_rigid + n_beads + n_nuisances
    if n_blocks == 0:
        raise ValueError(f"mode {mode!r} leaves nothing to move in this system")
    nuisance_steps = nuisance_step_scale * jnp.asarray(layout.nuisances.step_sizes)

    def proposal(key: jax.Array, theta: dict, log_scales: jnp.ndarray) -> dict:
        scales = jnp.exp(log_scales)
        key_pick, key_rot, key_trans, key_bead, key_nuis = jax.random.split(key, 5)
        block = jax.random.randint(key_pick, (), 0, n_blocks)
        proposed = dict(theta)

        if n_rigid:
            picked = (jnp.arange(layout.n_rigid_bodies) == block)[:, None]
            if mask.rotate_rigid:
                rotated = rotation_step(key_rot, theta["quaternions"], sigma_rotation * scales[0])
                proposed["quaternions"] = jnp.where(picked, rotated, theta["quaternions"])
            if mask.translate_rigid:
                moved = translation_step(key_trans, theta["translations"],
                                         sigma_translation * scales[1])
                proposed["translations"] = jnp.where(picked, moved, theta["translations"])

        if n_beads:
            picked = (jnp.arange(layout.n_beads) + n_rigid == block)[:, None]
            moved = translation_step(key_bead, theta["bead_coords"], sigma_bead * scales[2])
            proposed["bead_coords"] = jnp.where(picked, moved, theta["bead_coords"])

        if n_nuisances and "nuisances" in theta:
            picked = jnp.arange(layout.n_nuisances) + n_rigid + n_beads == block
            moved = nuisances.step(key_nuis, theta["nuisances"], nuisance_steps * scales[3])
            proposed["nuisances"] = jnp.where(picked, moved, theta["nuisances"])

        return proposed

    return proposal


def build_random_scan(
    layout: SystemLayout,
    sigma_rotation: float,
    sigma_translation: float,
    sigma_bead: float,
    mode: str = "all",
    nuisance_step_scale: float = 1.0,
) -> ProposalFn:
    """A proposal that moves exactly one block per call (see module docstring).

    Sigmas are per *block move*, so they can be IMP-sized (e.g. 0.15 rad,
    2 A) rather than shrunk for a joint move of every parameter. Within a
    picked rigid body, `mode` still decides whether rotation, translation or
    both move.
    """
    scaled = build_scaled_random_scan(layout, sigma_rotation, sigma_translation, sigma_bead,
                                      mode, nuisance_step_scale)
    unit = jnp.zeros(len(SCALE_GROUPS))

    def proposal(key: jax.Array, theta: dict) -> dict:
        return scaled(key, theta, unit)

    return proposal
