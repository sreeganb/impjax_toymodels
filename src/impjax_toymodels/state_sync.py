"""Bridge between a live IMP model and the reduced JAX sampling state.

Three operations, matching doc/design.tex Sections 3-4:

  extract(built, layout)          IMP model  -> reduced state theta (numpy)
  capture_template(ji)            IMP model  -> frozen (xyz, r) baseline, once
  make_expansion_fn(layout, ...)  reduced state theta -> full per-particle xyz
                                   (the map Phi; JIT-traceable, used inside the
                                   wrapper's log-density function)
  capture_model / make_jax_model_fn
                                  the same, for the *whole* JAX model dict a
                                   score function reads: "xyz", "r" and any
                                   extra per-particle arrays its restraints
                                   declared (e.g. "nuisance" for ISD
                                   restraints), with theta written into both
                                   "xyz" and "nuisance"
  apply(theta, layout, built)     reduced state theta -> write back into IMP

`ji.get_jax_model()["xyz"]` is a live view aliased to IMP's internal particle
storage (verified empirically -- see doc/design.tex, Assumption 1): mutating
the model changes previously-fetched dicts too. `capture_template` is the
only place that array is touched; it is copied immediately so everything
downstream is ordinary immutable JAX.
"""

from typing import Callable, Tuple

import jax
import jax.numpy as jnp
import numpy as np

import IMP
import IMP.algebra
import IMP.core

from . import nuisances
from .dof_layout import SystemLayout


def extract(built_system, layout: SystemLayout) -> dict:
    """Read the current reduced state (quaternions, translations, bead coords)
    out of the live IMP model."""
    quats = np.empty((layout.n_rigid_bodies, 4), dtype=np.float64)
    trans = np.empty((layout.n_rigid_bodies, 3), dtype=np.float64)
    for k, rb_layout in enumerate(layout.rigid_bodies):
        transform = rb_layout.rigid_body.get_reference_frame().get_transformation_to()
        quats[k] = transform.get_rotation().get_quaternion()
        trans[k] = transform.get_translation()

    beads = np.empty((layout.n_beads, 3), dtype=np.float64)
    for m, particle in enumerate(layout.bead_particles):
        beads[m] = IMP.core.XYZ(particle).get_coordinates()

    return {
        "quaternions": quats,
        "translations": trans,
        "bead_coords": beads,
        "nuisances": nuisances.extract(layout.nuisances),
    }


def capture_template(jax_interface) -> Tuple[np.ndarray, np.ndarray]:
    """Snapshot `ji.get_jax_model()` into ordinary (non-aliased) numpy arrays.

    Returns (template_xyz, r): the full per-particle coordinate array at
    build time (used to fill in rows that are not part of the sampled
    state -- see doc/design.tex Assumption 3) and the static per-particle
    radii `score_func` expects alongside "xyz".
    """
    model_dict = jax_interface.get_jax_model()
    return np.array(model_dict["xyz"]), np.array(model_dict["r"])


def make_expansion_fn(layout: SystemLayout, template_xyz: np.ndarray) -> Callable[[dict], jnp.ndarray]:
    """Build Phi: reduced state theta -> full (N, 3) per-particle xyz array.

    The returned function closes over the layout's (fixed) member indexes,
    local coordinates, and rigid-body ownership ids and the frozen template,
    so it takes only `theta` and is safe to call under `jax.jit`/`jax.grad`.
    All rigid bodies are rotated and scattered in one vectorized operation
    rather than a Python loop over rigid bodies.
    """
    base = jnp.asarray(template_xyz)
    if layout.n_rigid_bodies:
        all_member_indexes = jnp.asarray(
            np.concatenate([rb.member_particle_indexes for rb in layout.rigid_bodies]).astype(np.int32)
        )
        all_local_coords = jnp.asarray(
            np.concatenate([rb.local_coordinates for rb in layout.rigid_bodies], axis=0)
        )
        body_ids = jnp.asarray(
            np.concatenate([
                np.full(len(rb.member_particle_indexes), k, dtype=np.int32)
                for k, rb in enumerate(layout.rigid_bodies)
            ])
        )
    else:
        all_member_indexes = jnp.zeros((0,), dtype=jnp.int32)
        all_local_coords = jnp.zeros((0, 3), dtype=base.dtype)
        body_ids = jnp.zeros((0,), dtype=jnp.int32)
    bead_indexes = jnp.asarray(layout.bead_particle_indexes)

    def _rotate(q: jnp.ndarray, v: jnp.ndarray) -> jnp.ndarray:
        """Active rotation of v (..., 3) by unit quaternion(s) q (..., 4) = (w, x, y, z)."""
        w, qv = q[..., :1], q[..., 1:4]
        uv = jnp.cross(qv, v)
        uuv = jnp.cross(qv, uv)
        return v + 2.0 * (w * uv + uuv)

    def expand(theta: dict) -> jnp.ndarray:
        xyz = base
        if all_member_indexes.size:
            q_members = theta["quaternions"][body_ids]
            t_members = theta["translations"][body_ids]
            global_members = _rotate(q_members, all_local_coords) + t_members
            xyz = xyz.at[all_member_indexes].set(global_members)
        if bead_indexes.size:
            xyz = xyz.at[bead_indexes].set(theta["bead_coords"])
        return xyz

    return expand


def capture_model(jax_interface) -> dict:
    """Snapshot *every* entry of `ji.get_jax_model()`, copied (not aliased).

    `capture_template` keeps only "xyz" and "r"; a score function whose
    restraints use other per-particle attributes (IMP.isd restraints read
    "nuisance") needs those arrays too, or `score_func` raises KeyError. The
    keys present are exactly the ones the score function's restraints
    declared, so capturing all of them is always sufficient.

    Entries are copied leaf by leaf with `jax.tree_util.tree_map`, which keeps
    their container type. Since IMP develop 6a5512b8b1 (2026-09-25) Float
    attributes such as "nuisance" arrive as `IMP.jax._CompactArray` -- a
    pytree holding only the particles that have the attribute plus a static
    particle-index remap -- and it must stay one: IMP's restraints index it by
    particle index through that remap. Older IMPs give plain numpy arrays,
    for which this is just np.array(value).
    """
    return {key: jax.tree_util.tree_map(np.array, value)
            for key, value in jax_interface.get_jax_model().items()}


def make_jax_model_fn(layout: SystemLayout, template_model: dict) -> Callable[[dict], dict]:
    """Build theta -> the full JAX model dict a score function consumes.

    "xyz" comes from the expansion map Phi (make_expansion_fn); sampled
    nuisance values are written into the "nuisance" array at their particle
    indexes (clamped into their bounds -- see nuisances.clip_to_support, an
    out-of-bounds state is rejected by the support term regardless); every
    other array is the frozen template. JIT-traceable.
    """
    expand = make_expansion_fn(layout, template_model["xyz"])
    frozen = {key: jax.tree_util.tree_map(jnp.asarray, value)
              for key, value in template_model.items() if key != "xyz"}
    # A score function over, say, connectivity only reads no nuisances even
    # when the system samples some; then there is nothing to write.
    has_nuisance_array = nuisances.JAX_MODEL_KEY in frozen
    # Particle indexes stay numpy: a plain array accepts them in .at[], and an
    # IMP.jax._CompactArray maps them through its numpy remap, which a JAX
    # array would break under jit.
    nuisance_indexes = np.asarray(layout.nuisances.particle_indexes)

    def jax_model(theta: dict) -> dict:
        model = dict(frozen)
        model["xyz"] = expand(theta)
        if layout.n_nuisances and has_nuisance_array:
            values = nuisances.clip_to_support(theta["nuisances"], layout.nuisances)
            model[nuisances.JAX_MODEL_KEY] = frozen[nuisances.JAX_MODEL_KEY].at[nuisance_indexes].set(values)
        return model

    return jax_model


def apply(theta: dict, layout: SystemLayout, built_system) -> None:
    """Write a reduced state back into the live IMP model.

    Rigid bodies are moved via `set_reference_frame` (rotation + translation
    of the whole body, which also moves every member); beads are moved
    directly. Quaternions are renormalized defensively before being handed
    to IMP, since repeated composition (see proposals.py) can accumulate
    floating-point drift away from unit norm.
    """
    quats = np.asarray(theta["quaternions"])
    trans = np.asarray(theta["translations"])
    for k, rb_layout in enumerate(layout.rigid_bodies):
        q = quats[k]
        q = q / np.linalg.norm(q)
        rotation = IMP.algebra.Rotation3D(*q.tolist())
        transformation = IMP.algebra.Transformation3D(rotation, IMP.algebra.Vector3D(*trans[k].tolist()))
        rb_layout.rigid_body.set_reference_frame(IMP.algebra.ReferenceFrame3D(transformation))

    beads = np.asarray(theta["bead_coords"])
    for m, particle in enumerate(layout.bead_particles):
        coord = IMP.algebra.Vector3D(*beads[m].tolist())
        IMP.core.XYZ(particle).set_coordinates(coord)
        if IMP.core.NonRigidMember.get_is_setup(particle):
            rb = IMP.core.RigidMember(particle).get_rigid_body()
            local = rb.get_reference_frame().get_local_coordinates(coord)
            IMP.core.NonRigidMember(particle).set_internal_coordinates(local)

    if layout.n_nuisances and "nuisances" in theta:
        nuisances.apply(theta["nuisances"], layout.nuisances)
