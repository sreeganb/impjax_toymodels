"""Unit tests for sampling Bayesian nuisance parameters (nuisances.py and its
threading through dof_layout, state_sync, proposals and wrapper_impjax), and
for holding rigid bodies fixed (BuiltSystem.fixed_rigid_bodies).

The correctness check that matters most is the same one test_state_sync.py
makes for coordinates, extended to nuisances: the wrapper's JAX
log-likelihood at a random state -- structure AND sigma/psi -- must equal
minus IMP's own CPU score after that state is written back into IMP.
"""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

import IMP
import IMP.core
import IMP.isd

from impjax_toymodels import dof_layout, nuisances, proposals, state_sync, wrapper_impjax
from impjax_toymodels.system_info import BuiltSystem
from toy_fixture import build_crosslink_toy_system, build_rigid_only_system


class NuisanceDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.built, self.sf, self.sigma, self.psi = build_crosslink_toy_system()
        self.layout = dof_layout.build(self.built)

    def test_discovers_optimized_nuisances_with_bounds(self):
        self.assertEqual(self.layout.n_nuisances, 2)
        indexes = list(self.layout.nuisances.particle_indexes)
        self.assertEqual(indexes, sorted(indexes))
        by_index = dict(zip(indexes, zip(self.layout.nuisances.lower, self.layout.nuisances.upper)))
        self.assertEqual(by_index[int(self.psi.get_particle_index())], (1e-7, 0.4999999))
        self.assertEqual(by_index[int(self.sigma.get_particle_index())], (1e-7, 1000.0))

    def test_non_optimized_nuisances_are_not_sampled(self):
        IMP.isd.Nuisance(self.psi).set_nuisance_is_optimized(False)
        layout = dof_layout.build(self.built)
        self.assertEqual(list(layout.nuisances.particle_indexes), [int(self.sigma.get_particle_index())])

    def test_step_sizes_come_from_imp_normal_movers(self):
        mover = IMP.core.NormalMover([self.psi], IMP.FloatKeys([IMP.FloatKey("nuisance")]), 0.1)

        class DofWithMover:
            def get_movers(self_inner):
                return [mover]

        self.built.dof = DofWithMover()
        layout = nuisances.discover(self.built)
        steps = dict(zip(layout.particle_indexes, layout.step_sizes))
        self.assertAlmostEqual(steps[int(self.psi.get_particle_index())], 0.1)
        # sigma has no mover: falls back to a fraction of its bound width.
        self.assertAlmostEqual(steps[int(self.sigma.get_particle_index())],
                               nuisances.DEFAULT_STEP_FRACTION * (1000.0 - 1e-7))

    def test_flat_size_counts_nuisances(self):
        self.assertEqual(self.layout.flat_size,
                         7 * self.layout.n_rigid_bodies + 3 * self.layout.n_beads + 2)
        theta = state_sync.extract(self.built, self.layout)
        restored = dof_layout.unflatten(dof_layout.flatten(theta, self.layout), self.layout)
        np.testing.assert_allclose(restored["nuisances"], theta["nuisances"])


class NuisanceStateSyncTests(unittest.TestCase):
    def setUp(self):
        self.built, self.sf, self.sigma, self.psi = build_crosslink_toy_system()
        self.layout = dof_layout.build(self.built)

    def test_extract_apply_roundtrip(self):
        theta = state_sync.extract(self.built, self.layout)
        theta["nuisances"] = np.array([7.5, 0.1])
        state_sync.apply(theta, self.layout, self.built)
        np.testing.assert_allclose(state_sync.extract(self.built, self.layout)["nuisances"], [7.5, 0.1])

    def test_jax_log_likelihood_matches_cpu_at_random_states(self):
        context = wrapper_impjax.build_log_prob(self.built, self.sf)
        log_likelihood = jax.jit(context.log_likelihood_fn)
        rng = np.random.default_rng(0)
        theta = state_sync.extract(self.built, self.layout)
        for _ in range(4):
            trial = dict(theta)
            trial["translations"] = theta["translations"] + rng.normal(0, 3.0, theta["translations"].shape)
            trial["bead_coords"] = theta["bead_coords"] + rng.normal(0, 3.0, theta["bead_coords"].shape)
            trial["nuisances"] = np.array([rng.uniform(0.5, 30.0), rng.uniform(0.02, 0.45)])
            jax_value = float(log_likelihood(jax.tree_util.tree_map(jnp.asarray, trial)))
            state_sync.apply(trial, self.layout, self.built)
            cpu_value = -self.sf.evaluate(False)
            self.assertAlmostEqual(jax_value, cpu_value, delta=1e-4 * max(1.0, abs(cpu_value)))

    def test_support_rejects_out_of_bounds_nuisances(self):
        context = wrapper_impjax.build_log_prob(self.built, self.sf)
        theta = jax.tree_util.tree_map(jnp.asarray, state_sync.extract(self.built, self.layout))
        self.assertTrue(np.isfinite(float(context.log_prob_fn(theta))))
        psi_slot = list(self.layout.nuisances.particle_indexes).index(int(self.psi.get_particle_index()))
        bad = dict(theta, nuisances=theta["nuisances"].at[psi_slot].set(0.7))
        self.assertEqual(float(context.log_prob_fn(bad)), -np.inf)


class NuisanceProposalTests(unittest.TestCase):
    def setUp(self):
        self.built, self.sf, _, _ = build_crosslink_toy_system()
        self.layout = dof_layout.build(self.built)
        self.theta = jax.tree_util.tree_map(jnp.asarray, state_sync.extract(self.built, self.layout))

    def _propose(self, mode):
        proposal = proposals.build_composite(self.layout, 0.05, 1.0, 1.0, mode=mode)
        return proposal(jax.random.PRNGKey(0), self.theta)

    def test_only_nuisances_move_in_nuisances_mode(self):
        proposed = self._propose("nuisances")
        self.assertFalse(np.allclose(proposed["nuisances"], self.theta["nuisances"]))
        for key in ("quaternions", "translations", "bead_coords"):
            np.testing.assert_array_equal(proposed[key], self.theta[key])

    def test_structural_modes_hold_nuisances(self):
        for mode in ("rotation", "translation", "rigid", "beads"):
            np.testing.assert_array_equal(self._propose(mode)["nuisances"], self.theta["nuisances"])

    def test_proposal_preserves_pytree_structure(self):
        self.assertEqual(jax.tree_util.tree_structure(self._propose("all")),
                         jax.tree_util.tree_structure(self.theta))
        three_keys = {k: v for k, v in self.theta.items() if k != "nuisances"}
        proposal = proposals.build_composite(self.layout, 0.05, 1.0, 1.0, mode="all")
        self.assertEqual(set(proposal(jax.random.PRNGKey(0), three_keys)), set(three_keys))

    def test_nuisance_step_is_symmetric(self):
        """Gaussian additive step: q(x -> y) == q(y -> x) for the same draw."""
        key = jax.random.PRNGKey(3)
        steps = jnp.asarray(self.layout.nuisances.step_sizes)
        x = self.theta["nuisances"]
        y = nuisances.step(key, x, steps)
        np.testing.assert_allclose(np.asarray(y - x), -np.asarray(x - y))


class NuisanceSamplingTests(unittest.TestCase):
    def test_rmh_in_nuisances_mode_moves_only_nuisances(self):
        built, sf, _, _ = build_crosslink_toy_system()
        layout = dof_layout.build(built)
        before = state_sync.extract(built, layout)
        positions, log_probs, acceptance = wrapper_impjax.run_sampling(
            built, sf, jax.random.PRNGKey(1), n_steps=200, mode="nuisances", verbose=False)
        self.assertTrue(np.all(np.isfinite(log_probs)))
        self.assertGreater(acceptance, 0.0)
        last = positions[-1]
        self.assertFalse(np.allclose(last["nuisances"], before["nuisances"]))
        np.testing.assert_allclose(last["translations"], before["translations"], atol=1e-5)
        self.assertTrue(np.all(last["nuisances"] >= layout.nuisances.lower))
        self.assertTrue(np.all(last["nuisances"] <= layout.nuisances.upper))


class FixedRigidBodyTests(unittest.TestCase):
    def test_fixed_rigid_body_is_not_sampled_and_stays_put(self):
        built, sf = build_rigid_only_system()
        rigid_bodies, _ = built.rigid_bodies_and_beads()
        fixed_built = BuiltSystem(built.model, built.system, built.state, built.root_hier,
                                  built.dof, built.molecules, fixed_rigid_bodies=[rigid_bodies[0]])
        layout = dof_layout.build(fixed_built)
        self.assertEqual(layout.n_rigid_bodies, 1)
        self.assertEqual(int(layout.rigid_bodies[0].rigid_body.get_particle_index()),
                         int(rigid_bodies[1].get_particle_index()))

        template_xyz, _ = state_sync.capture_template(sf._get_jax())
        expand = state_sync.make_expansion_fn(layout, template_xyz)
        theta = state_sync.extract(fixed_built, layout)
        theta["translations"] = theta["translations"] + 10.0
        xyz = np.asarray(expand(jax.tree_util.tree_map(jnp.asarray, theta)))
        fixed_rows = [int(m.get_particle_index()) for m in rigid_bodies[0].get_rigid_members()]
        np.testing.assert_allclose(xyz[fixed_rows], template_xyz[fixed_rows])


if __name__ == "__main__":
    unittest.main()
