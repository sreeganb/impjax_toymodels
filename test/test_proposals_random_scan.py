"""Unit tests for proposals_random_scan.py: one block moved per proposal.

Structure: each proposal changes exactly one block (one rigid body's pose,
one bead, or one nuisance), blocks are picked uniformly, and the sampling
mode restricts which blocks exist. Correctness: a symmetric proposal driven
by blackjax.rmh must sample the target, so on a Gaussian target over every
translational and nuisance coordinate the chains must reproduce its mean and
variance -- a wrong (asymmetric) mixture would bias them.
"""

import types
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from impjax_toymodels import proposals_random_scan, rmh_chains, wrapper_impjax
from toy_fixture import build_crosslink_toy_system

K, M, P = 2, 3, 2  # rigid bodies, beads, nuisances in the synthetic layout


def synthetic_layout():
    """Just the attributes the proposal reads -- no IMP system needed."""
    return types.SimpleNamespace(
        n_rigid_bodies=K, n_beads=M, n_nuisances=P,
        nuisances=types.SimpleNamespace(step_sizes=np.array([0.5, 0.1])))


def synthetic_theta():
    quats = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (K, 1))
    return {"quaternions": jnp.asarray(quats), "translations": jnp.zeros((K, 3)),
            "bead_coords": jnp.zeros((M, 3)), "nuisances": jnp.array([2.0, 0.25])}


def changed_blocks(before, after):
    """Labels of the blocks whose values differ at all.

    Exact comparison on purpose: blocks that were not picked are copied
    unchanged (jnp.where), while a picked block can legitimately move by a
    tiny Gaussian draw that a tolerance would miss.
    """
    def differs(a, b):
        return bool(np.any(np.asarray(a) != np.asarray(b)))

    labels = [("rigid", k) for k in range(K)
              if differs(before["quaternions"][k], after["quaternions"][k])
              or differs(before["translations"][k], after["translations"][k])]
    labels += [("bead", m) for m in range(M)
               if differs(before["bead_coords"][m], after["bead_coords"][m])]
    labels += [("nuisance", p) for p in range(P)
               if differs(before["nuisances"][p], after["nuisances"][p])]
    return labels


class StructureTests(unittest.TestCase):
    def setUp(self):
        self.theta = synthetic_theta()

    def _proposal(self, mode="all"):
        return proposals_random_scan.build_random_scan(synthetic_layout(), 0.2, 2.0, 2.0, mode=mode)

    def test_exactly_one_block_moves(self):
        proposal = jax.jit(self._proposal())
        for i in range(50):
            moved = changed_blocks(self.theta, proposal(jax.random.PRNGKey(i), self.theta))
            self.assertEqual(len(moved), 1, moved)

    def test_rigid_block_moves_rotation_and_translation_together(self):
        proposal = jax.jit(self._proposal())
        for i in range(50):
            after = proposal(jax.random.PRNGKey(i), self.theta)
            moved = changed_blocks(self.theta, after)
            if moved[0][0] == "rigid":
                k = moved[0][1]
                self.assertFalse(np.allclose(after["quaternions"][k], self.theta["quaternions"][k]))
                self.assertFalse(np.allclose(after["translations"][k], self.theta["translations"][k]))
                return
        self.fail("no rigid-body block picked in 50 draws")

    def test_blocks_are_picked_uniformly(self):
        proposal = jax.jit(self._proposal())
        counts = {}
        n = 2000
        for i in range(n):
            label = changed_blocks(self.theta, proposal(jax.random.PRNGKey(i), self.theta))[0]
            counts[label] = counts.get(label, 0) + 1
        self.assertEqual(len(counts), K + M + P)
        expected = n / (K + M + P)
        for label, count in counts.items():
            self.assertLess(abs(count - expected), 5 * np.sqrt(expected), label)

    def test_modes_restrict_the_blocks(self):
        for mode, kinds in (("rigid", {"rigid"}), ("beads", {"bead"}), ("nuisances", {"nuisance"})):
            proposal = jax.jit(self._proposal(mode))
            seen = {changed_blocks(self.theta, proposal(jax.random.PRNGKey(i), self.theta))[0][0]
                    for i in range(60)}
            self.assertEqual(seen, kinds, mode)

    def test_structure_is_preserved(self):
        after = self._proposal()(jax.random.PRNGKey(0), self.theta)
        self.assertEqual(jax.tree_util.tree_structure(after), jax.tree_util.tree_structure(self.theta))


class DetailedBalanceTests(unittest.TestCase):
    def test_samples_a_gaussian_target(self):
        """Gaussian on translations, beads and nuisances; flat over rotations."""
        mean_t, mean_b, mean_n = 1.0, -2.0, np.array([5.0, 0.3])
        sd_t, sd_b, sd_n = 1.5, 0.8, np.array([2.0, 0.05])

        def log_prob(theta):
            return -0.5 * (jnp.sum(((theta["translations"] - mean_t) / sd_t) ** 2)
                           + jnp.sum(((theta["bead_coords"] - mean_b) / sd_b) ** 2)
                           + jnp.sum(((theta["nuisances"] - mean_n) / sd_n) ** 2))

        proposal = proposals_random_scan.build_random_scan(synthetic_layout(), 0.3, 2.0, 1.0)
        n_chains = 64
        start = jax.tree_util.tree_map(lambda leaf: jnp.stack([leaf] * n_chains), synthetic_theta())
        start["nuisances"] = jnp.tile(jnp.asarray(mean_n), (n_chains, 1))
        result = rmh_chains.run_chains(jax.random.PRNGKey(0), log_prob, start, proposal,
                                       n_steps=20000, thin=20, block_size=10000, verbose=False)
        kept = jax.tree_util.tree_map(lambda leaf: np.asarray(leaf)[200:], result.samples)
        translations = kept["translations"].reshape(-1)
        beads = kept["bead_coords"].reshape(-1)
        nuis = kept["nuisances"].reshape(-1, P)
        np.testing.assert_allclose([translations.mean(), translations.std()], [mean_t, sd_t], atol=0.1)
        np.testing.assert_allclose([beads.mean(), beads.std()], [mean_b, sd_b], atol=0.06)
        np.testing.assert_allclose(nuis[:, 0].mean(), mean_n[0], atol=0.15)
        np.testing.assert_allclose(nuis[:, 1].mean(), mean_n[1], atol=0.004)
        np.testing.assert_allclose(nuis.std(axis=0), sd_n, rtol=0.08)


class WrapperTests(unittest.TestCase):
    def test_wrapper_runs_random_scan_on_an_imp_system(self):
        built, sf, _, _ = build_crosslink_toy_system()
        _, log_probs, acceptance = wrapper_impjax.run_sampling(
            built, sf, jax.random.PRNGKey(0), n_steps=300, proposal_scheme="random_scan",
            sigma_rotation=0.15, sigma_translation=2.0, sigma_bead=2.0, verbose=False)
        self.assertTrue(np.all(np.isfinite(log_probs)))
        self.assertGreater(acceptance, 0.05)

    def test_unknown_scheme_is_rejected(self):
        built, sf, _, _ = build_crosslink_toy_system()
        with self.assertRaises(ValueError):
            wrapper_impjax.run_sampling(built, sf, jax.random.PRNGKey(0), n_steps=1,
                                        proposal_scheme="gibbs", verbose=False)


if __name__ == "__main__":
    unittest.main()
