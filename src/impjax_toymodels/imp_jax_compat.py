"""JAX exports IMP itself is missing (or gets wrong) for Bayesian ISD restraints.

Every PMI `CrossLinkingMassSpectrometryRestraint` scores through three IMP.isd
restraint types whose JAX export, as of IMP develop-c881750dcd, is unusable:

  IMP.isd.LogWrapper       Wraps restraints that return *probabilities* p_i
                           (e.g. CrossLinkMSRestraint with get_log_prob False)
                           and scores -sum_i log p_i. It defines no `_get_jax`
                           of its own, so it inherits IMP.RestraintSet's, which
                           SUMS the children -- i.e. returns sum_i p_i. Measured
                           on the mzIdentML PDH system: JAX 18.83 vs CPU 142.56.
                           Worse than a wrong number: lowering sum_i p_i means
                           *violating* crosslinks, so a sampler driven by the
                           raw export is pushed away from the data.
  IMP.isd.UniformPrior     Nuisance-bounds prior. No `_get_jax` at all.
  IMP.isd.JeffreysRestraint  Jeffreys prior 1/x on a scale nuisance (psi).
                           No `_get_jax` at all.

`install()` attaches a correct `_get_jax` to each of these classes, but only
where IMP does not define one on the class itself -- so once IMP ships its own
export, IMP's wins and this module becomes a no-op. The C++ formulas were
confirmed numerically against `unprotected_evaluate` (test_imp_jax_compat.py
re-checks every one of them on every run):

  LogWrapper     score = -sum_i log(p_i),  p_i = child JAX score (probability)
  UniformPrior   score = 0.5 * k * (max(0, x - upper) + max(0, lower - x))^2
  Jeffreys       score = log(x)

These are scoring functions, not samplers -- nothing here touches BlackJAX
(planning.md: samplers are never reimplemented). This is exactly the fix that
belongs upstream in IMP.isd; the module exists so sampling is correct today.
"""

import logging
import struct
from typing import Tuple

import IMP
import IMP.isd

logger = logging.getLogger(__name__)


def _logwrapper_get_jax(self, space=None):
    """JAX export for IMP.isd.LogWrapper: -sum_i log(p_i) over its children.

    Each child's own JAX export returns its probability p_i (CrossLinkMSRestraint
    with get_log_prob False -- how PMI builds them); the wrapper's job is the
    log, exactly as the C++ `LogWrapper::do_add_score_and_derivatives` does.
    """
    import jax.numpy as jnp
    from IMP._jax_util import JAXRestraintInfo

    children = [
        (r.get_derived_object()._get_jax(space) if space is not None
         else r.get_derived_object()._get_jax())
        for r in self.restraints
    ]
    child_funcs = [child.score_func for child in children]
    keys = frozenset(key for child in children for key in child._keys)

    def score_func(jax_model):
        # Accumulate log p_i one child at a time rather than log(prod p_i):
        # 77 crosslinks with p ~ 0.1 would underflow a float32 product.
        total = 0.0
        for fn in child_funcs:
            total = total - jnp.log(fn(jax_model))
        return total

    return JAXRestraintInfo(m=self.get_model(), score_func=score_func,
                            weight=self.get_weight(), keys=keys)


def _single_scale_index(restraint) -> int:
    """Particle index of the one Scale nuisance a one-particle ISD prior acts on."""
    inputs = restraint.get_inputs()
    if len(inputs) != 1:
        raise NotImplementedError(
            f"{restraint.get_name()}: expected exactly one input particle, got {len(inputs)}")
    return int(IMP.Particle.get_from(inputs[0]).get_index())


def uniform_prior_parameters(restraint) -> Tuple[float, float, float]:
    """(k, lower, upper) of an IMP.isd.UniformPrior.

    IMP exposes no getters for these. They are recovered from the tail of the
    restraint's own binary serialization (the C++ serializes the Restraint
    base, the particle, then upper, lower, k as three little-endian doubles),
    then **verified** against IMP's CPU evaluation at several nuisance values
    straddling both bounds. A layout change in a future IMP therefore raises
    here instead of silently mis-scoring.
    """
    upper, lower, k = struct.unpack("<3d", restraint._get_as_binary()[-24:])
    _verify_uniform_prior(restraint, k, lower, upper)
    return k, lower, upper


def _uniform_prior_score(x: float, k: float, lower: float, upper: float) -> float:
    """The C++ UniformPrior score, in plain Python, for verification."""
    overshoot = max(0.0, x - upper) + max(0.0, lower - x)
    return 0.5 * k * overshoot * overshoot


def _verify_uniform_prior(restraint, k: float, lower: float, upper: float) -> None:
    """Check recovered UniformPrior parameters against IMP, restoring the nuisance."""
    model = restraint.get_model()
    scale = IMP.isd.Scale(model, IMP.ParticleIndex(_single_scale_index(restraint)))
    original = scale.get_scale()
    if not (k > 0 and lower < upper):
        raise NotImplementedError(
            f"{restraint.get_name()}: implausible UniformPrior parameters "
            f"k={k} lower={lower} upper={upper}; IMP's serialization layout changed?")
    width = upper - lower
    probes = (lower - 0.01 * width, lower, 0.5 * (lower + upper), upper, upper + 0.01 * width)
    try:
        for x in probes:
            scale.set_scale(x)
            actual_x = scale.get_scale()  # the Nuisance bounds may clamp the probe
            expected = _uniform_prior_score(actual_x, k, lower, upper)
            got = restraint.unprotected_evaluate(None)
            if abs(got - expected) > 1e-6 * max(1.0, abs(expected)):
                raise NotImplementedError(
                    f"{restraint.get_name()}: recovered UniformPrior parameters do not "
                    f"reproduce IMP (x={actual_x}: IMP {got}, recovered {expected})")
    finally:
        scale.set_scale(original)


def _uniform_prior_get_jax(self, space=None):
    """JAX export for IMP.isd.UniformPrior: harmonic walls outside [lower, upper]."""
    import jax.numpy as jnp

    k, lower, upper = uniform_prior_parameters(self)
    index = _single_scale_index(self)

    def score_func(jax_model):
        x = jax_model["nuisance"][index]
        overshoot = jnp.maximum(0.0, x - upper) + jnp.maximum(0.0, lower - x)
        return 0.5 * k * overshoot * overshoot

    return self._wrap_jax(score_func, keys=[IMP.isd.Scale.get_scale_key()])


def _jeffreys_get_jax(self, space=None):
    """JAX export for IMP.isd.JeffreysRestraint: score = log(x), i.e. p(x) ~ 1/x."""
    import jax.numpy as jnp

    index = _single_scale_index(self)

    def score_func(jax_model):
        return jnp.log(jax_model["nuisance"][index])

    return self._wrap_jax(score_func, keys=[IMP.isd.Scale.get_scale_key()])


#: class -> the `_get_jax` this module supplies for it.
_EXPORTS = {
    IMP.isd.LogWrapper: _logwrapper_get_jax,
    IMP.isd.UniformPrior: _uniform_prior_get_jax,
    IMP.isd.JeffreysRestraint: _jeffreys_get_jax,
}


def install() -> Tuple[str, ...]:
    """Attach the missing JAX exports; return the names of the classes patched.

    Idempotent. A class that defines `_get_jax` itself (i.e. a future IMP that
    ships its own export) is left alone; only an inherited or absent one is
    replaced. Call before any `RestraintsScoringFunction._get_jax()`.
    """
    patched = []
    for cls, export in _EXPORTS.items():
        own = cls.__dict__.get("_get_jax")
        if own is export:
            continue  # already installed
        if own is not None:
            logger.info("IMP provides its own %s._get_jax; not overriding it", cls.__name__)
            continue
        cls._get_jax = export
        patched.append(cls.__name__)
    if patched:
        logger.info("imp_jax_compat: installed JAX exports for %s", ", ".join(patched))
    return tuple(patched)
