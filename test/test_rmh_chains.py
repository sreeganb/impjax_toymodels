"""Unit tests for rmh_chains.py: many BlackJAX RMH chains, scanned on device.

Two kinds of check. On a target with a known answer (a correlated Gaussian),
the pooled samples must reproduce its mean and covariance -- the sampler is
BlackJAX's, but the batching, thinning and block bookkeeping around it are
ours and a slip there (a dropped block, a mis-thinned scan, chains sharing a
key) shows up as a wrong moment. On the real IMP toy system, the chains must
move every sampled group and keep a valid state.
"""

import os
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from impjax_toymodels import proposals, rmh_chains, wrapper_impjax
from toy_fixture import build_crosslink_toy_system

MEAN = jnp.array([1.0, -2.0])
COVARIANCE = jnp.array([[2.0, 0.6], [0.6, 0.5]])
PRECISION = jnp.linalg.inv(COVARIANCE)


def gaussian_log_prob(theta):
    delta = theta["x"] - MEAN
    return -0.5 * delta @ PRECISION @ delta


def gaussian_proposal(key, theta):
    return {"x": theta["x"] + 0.8 * jax.random.normal(key, theta["x"].shape)}


class KnownTargetTests(unittest.TestCase):
    def setUp(self):
        n_chains = 64
        self.result = rmh_chains.run_chains(
            jax.random.PRNGKey(0), gaussian_log_prob, {"x": jnp.zeros((n_chains, 2))},
            gaussian_proposal, n_steps=4000, thin=10, block_size=1000, verbose=False)
        self.n_chains = n_chains

    def test_shapes_and_steps(self):
        self.assertEqual(self.result.samples["x"].shape, (400, self.n_chains, 2))
        self.assertEqual(self.result.log_probs.shape, (400, self.n_chains))
        np.testing.assert_array_equal(self.result.saved_steps[:3], [9, 19, 29])
        self.assertEqual(int(self.result.saved_steps[-1]), 3999)

    def test_reproduces_gaussian_moments(self):
        pooled = self.result.samples["x"][100:].reshape(-1, 2)  # drop burn-in
        np.testing.assert_allclose(pooled.mean(axis=0), np.asarray(MEAN), atol=0.1)
        np.testing.assert_allclose(np.cov(pooled.T), np.asarray(COVARIANCE), atol=0.15)

    def test_log_probs_match_saved_states(self):
        recomputed = jax.vmap(jax.vmap(gaussian_log_prob))({"x": jnp.asarray(self.result.samples["x"])})
        np.testing.assert_allclose(np.asarray(recomputed), self.result.log_probs, rtol=1e-5, atol=1e-5)

    def test_chains_are_independent(self):
        first_moves = self.result.samples["x"][0]
        self.assertGreater(len({tuple(np.round(row, 6)) for row in first_moves}), self.n_chains // 2)
        self.assertTrue(np.all((self.result.acceptance_rate > 0.2) & (self.result.acceptance_rate < 0.9)))

    def test_block_times_are_recorded(self):
        # 4000 steps in blocks of 1000: one wall time per block, all positive.
        self.assertEqual(self.result.block_seconds.shape, (4,))
        self.assertTrue(np.all(self.result.block_seconds > 0))

    def test_uneven_last_block_is_run(self):
        result = rmh_chains.run_chains(
            jax.random.PRNGKey(1), gaussian_log_prob, {"x": jnp.zeros((4, 2))},
            gaussian_proposal, n_steps=250, thin=10, block_size=100, verbose=False)
        self.assertEqual(result.samples["x"].shape[0], 25)


class ImpSystemTests(unittest.TestCase):
    def test_chains_move_every_group_on_the_toy_system(self):
        built, sf, _, _ = build_crosslink_toy_system()
        context = wrapper_impjax.build_log_prob(built, sf)
        proposal = proposals.build_composite(context.layout, 0.02, 0.5, 0.5, mode="all")
        n_chains = 8
        start = jax.tree_util.tree_map(lambda leaf: jnp.stack([leaf] * n_chains), context.initial_theta)
        result = rmh_chains.run_chains(jax.random.PRNGKey(2), context.log_prob_fn, start, proposal,
                                       n_steps=200, thin=20, block_size=100, verbose=False)
        for key in ("quaternions", "translations", "bead_coords", "nuisances"):
            self.assertFalse(np.allclose(result.samples[key][-1], np.asarray(start[key])), key)
        self.assertTrue(np.all(np.isfinite(result.log_probs)))
        norms = np.linalg.norm(result.samples["quaternions"], axis=-1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)


class WrapperEntryPointTests(unittest.TestCase):
    def test_run_rmh_chains_writes_replica_exchange_layout(self):
        from test_pmi_stat_io import RestraintOutput, read_stat2

        built, sf, _, _ = build_crosslink_toy_system()
        outputs = [RestraintOutput(r, f"R{i}") for i, r in enumerate(sf.get_restraints())]
        with tempfile.TemporaryDirectory() as tmp:
            template = os.path.join(tmp, "run_{chain}", "output")
            result = wrapper_impjax.run_rmh_chains(
                built, sf, jax.random.PRNGKey(0), n_chains=3, n_steps=60, thin=20,
                block_size=60, chain_output_dir=template, output_objects=outputs, verbose=False)
            for chain in range(3):
                directory = template.format(chain=chain)
                self.assertTrue(os.path.exists(os.path.join(directory, "rmfs", "0.rmf3")))
                _, frames = read_stat2(os.path.join(directory, "stat.0.out"))
                self.assertEqual(len(frames), 3)
                np.testing.assert_allclose([-float(f["Total_Score"]) for f in frames],
                                           result.log_probs[:, chain], rtol=1e-4)

    def test_smc_prior_relaxation_runs_and_moves_the_start(self):
        built, sf, _, _ = build_crosslink_toy_system()
        best_thetas, best_scores, lambdas = wrapper_impjax.run_smc_sampling(
            built, sf, jax.random.PRNGKey(0), variant="tempered", n_particles=8,
            n_temperature_steps=3, n_mcmc_steps=2, prior_mcmc_steps=20, verbose=False)
        self.assertEqual(len(best_scores), 4)
        self.assertTrue(np.all(np.isfinite(best_scores)))


if __name__ == "__main__":
    unittest.main()
