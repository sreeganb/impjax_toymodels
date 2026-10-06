"""Unit tests for imp_jax_compat.py: the JAX exports IMP is missing for ISD restraints.

Every check is JAX-vs-CPU on the same configuration: IMP's own C++
`evaluate()` is the ground truth, as in test_state_sync.py. The system is
hand-built (no PMI topology) so the test is fast and pins down exactly the
restraint types a PMI CrossLinkingMassSpectrometryRestraint produces: a
LogWrapper of CrossLinkMSRestraints over sigma/psi Scale nuisances, plus
the UniformPrior and JeffreysRestraint PMI puts on those nuisances.
"""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

import IMP
import IMP.algebra
import IMP.core
import IMP.isd

from impjax_toymodels import imp_jax_compat

imp_jax_compat.install()


def _scale(model, value, lower, upper):
    """A Scale nuisance with IMP.isd.Nuisance bounds, as PMI's SetupNuisance makes."""
    particle = IMP.isd.Scale.setup_particle(IMP.Particle(model), value)
    scale = IMP.isd.Scale(particle)
    scale.set_lower(lower)
    scale.set_upper(upper)
    return particle


class CrosslinkFixture:
    """Six beads, three crosslinks, one shared sigma and one shared psi."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.model = IMP.Model()
        self.beads = []
        for _ in range(6):
            particle = IMP.Particle(self.model)
            IMP.core.XYZR.setup_particle(
                particle, IMP.algebra.Sphere3D(IMP.algebra.Vector3D(*rng.uniform(-30, 30, 3)), 4.0))
            self.beads.append(particle)
        self.sigma = _scale(self.model, 2.0, 1e-7, 1000.0)
        self.psi = _scale(self.model, 0.25, 1e-7, 0.4999999)

        self.crosslinks = []
        for i, j in ((0, 1), (2, 3), (1, 4)):
            xl = IMP.isd.CrossLinkMSRestraint(self.model, 25.0, 0.01)
            xl.add_contribution((self.beads[i], self.beads[j]), (self.sigma, self.sigma), self.psi)
            self.crosslinks.append(xl)
        self.log_wrapper = IMP.isd.LogWrapper(self.crosslinks, 1.0)
        self.sigma_prior = IMP.isd.UniformPrior(self.model, self.sigma, 1e9, 100.0, 0.01)
        self.psi_prior = IMP.isd.UniformPrior(self.model, self.psi, 1e9, 0.49, 0.01)
        self.psi_jeffreys = IMP.isd.JeffreysRestraint(self.model, self.psi)

    def randomize(self, rng):
        for bead in self.beads:
            IMP.core.XYZ(bead).set_coordinates(IMP.algebra.Vector3D(*rng.uniform(-30, 30, 3)))
        IMP.isd.Scale(self.sigma).set_scale(rng.uniform(0.5, 20.0))
        IMP.isd.Scale(self.psi).set_scale(rng.uniform(0.02, 0.45))


def cpu_and_jax(restraints):
    """Score `restraints` with IMP's CPU evaluate and with the JAX export."""
    score_function = IMP.core.RestraintsScoringFunction(restraints)
    cpu = score_function.evaluate(False)
    jax_interface = score_function._get_jax()
    return cpu, float(jax_interface.score_func(jax_interface.get_jax_model()))


class LogWrapperExportTests(unittest.TestCase):
    def test_logwrapper_matches_cpu_across_configurations(self):
        fixture = CrosslinkFixture()
        rng = np.random.default_rng(1)
        for _ in range(5):
            fixture.randomize(rng)
            cpu, jax_score = cpu_and_jax([fixture.log_wrapper])
            self.assertAlmostEqual(jax_score, cpu, delta=1e-4 * max(1.0, abs(cpu)))

    def test_logwrapper_is_minus_sum_log_of_children(self):
        fixture = CrosslinkFixture()
        probabilities = [xl.unprotected_evaluate(None) for xl in fixture.crosslinks]
        _, jax_score = cpu_and_jax([fixture.log_wrapper])
        self.assertAlmostEqual(jax_score, -np.sum(np.log(probabilities)), places=4)
        # And specifically NOT the inherited RestraintSet behaviour (sum of p).
        self.assertNotAlmostEqual(jax_score, np.sum(probabilities), places=2)

    def test_logwrapper_score_depends_on_nuisances(self):
        """The export must read sigma/psi from the JAX model, not freeze them."""
        fixture = CrosslinkFixture()
        jax_interface = IMP.core.RestraintsScoringFunction([fixture.log_wrapper])._get_jax()
        jax_model = dict(jax_interface.get_jax_model())
        base = float(jax_interface.score_func(jax_model))
        # Since IMP develop 2026-09-25 this is an IMP.jax._CompactArray indexed
        # by particle index through .at[]; before, a dense numpy array.
        nuisance = jax_model["nuisance"]
        psi_index = int(fixture.psi.get_particle_index())
        if hasattr(nuisance, "remap"):
            # Its data arrive as numpy; .at[] needs a JAX array (as the wrapper's
            # state_sync.make_jax_model_fn does with tree_map(jnp.asarray, ...)).
            nuisance = jax.tree_util.tree_map(jnp.asarray, nuisance)
            jax_model["nuisance"] = nuisance.at[psi_index].set(0.05)
        else:
            nuisance = np.array(nuisance, copy=True)
            nuisance[psi_index] = 0.05
            jax_model["nuisance"] = nuisance
        self.assertNotAlmostEqual(float(jax_interface.score_func(jax_model)), base, places=3)


class NuisancePriorExportTests(unittest.TestCase):
    def test_uniform_prior_matches_cpu_inside_and_outside_bounds(self):
        fixture = CrosslinkFixture()
        psi = IMP.isd.Scale(fixture.psi)
        for value in (0.005, 0.0099, 0.01, 0.25, 0.49, 0.495):
            psi.set_scale(value)
            cpu, jax_score = cpu_and_jax([fixture.psi_prior])
            self.assertAlmostEqual(jax_score, cpu, delta=1e-5 * max(1.0, abs(cpu)))

    def test_uniform_prior_parameters_are_recovered(self):
        fixture = CrosslinkFixture()
        k, lower, upper = imp_jax_compat.uniform_prior_parameters(fixture.sigma_prior)
        self.assertEqual((k, lower, upper), (1e9, 0.01, 100.0))

    def test_uniform_prior_recovery_leaves_nuisance_untouched(self):
        fixture = CrosslinkFixture()
        IMP.isd.Scale(fixture.psi).set_scale(0.3)
        imp_jax_compat.uniform_prior_parameters(fixture.psi_prior)
        self.assertEqual(IMP.isd.Scale(fixture.psi).get_scale(), 0.3)

    def test_jeffreys_matches_cpu(self):
        fixture = CrosslinkFixture()
        for value in (0.02, 0.25, 0.45):
            IMP.isd.Scale(fixture.psi).set_scale(value)
            cpu, jax_score = cpu_and_jax([fixture.psi_jeffreys])
            self.assertAlmostEqual(jax_score, cpu, places=5)

    def test_full_pmi_style_score_matches_cpu(self):
        """Data + both nuisance priors in one scoring function, as PMI adds them."""
        fixture = CrosslinkFixture()
        rng = np.random.default_rng(2)
        restraints = [fixture.log_wrapper, fixture.sigma_prior, fixture.psi_prior, fixture.psi_jeffreys]
        for _ in range(3):
            fixture.randomize(rng)
            cpu, jax_score = cpu_and_jax(restraints)
            self.assertAlmostEqual(jax_score, cpu, delta=1e-4 * max(1.0, abs(cpu)))


class InstallTests(unittest.TestCase):
    def test_install_is_idempotent_and_defers_to_imp(self):
        self.assertEqual(imp_jax_compat.install(), ())
        own = IMP.isd.LogWrapper.__dict__.get("_get_jax")
        if own is not imp_jax_compat._logwrapper_get_jax:
            # IMP ships its own export (develop since 2026-08-15): ours must not
            # have replaced it, and the CPU comparisons above test IMP's.
            self.assertIsNotNone(own)


if __name__ == "__main__":
    unittest.main()
