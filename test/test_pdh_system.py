"""Integration tests for the mzIdentML PDH E2/E3 example (examples/mzIdentML_tutorial_blackjax).

Pins down the facts the example's comparison with Arthur's replica exchange
rests on: the crosslink set is his (77 pairs, by composition), the sampled
state is his DOFs plus the two nuisances with E3 held fixed, the SMC
prior/likelihood split adds up to exactly the function ReplicaExchange
scores, and the JAX log-density equals minus IMP's CPU score up to the one
known constant (IMP's JAX excluded volume counts intra-rigid-body pairs).

Skipped if Arthur's input folder (examples/mzIdentML_tutorial/data) is absent.
"""

import collections
import os
import sys
import unittest

import jax
import numpy as np

import IMP

EXAMPLE_DIR = os.path.join(os.path.dirname(__file__), "..", "examples", "mzIdentML_tutorial_blackjax")
if EXAMPLE_DIR not in sys.path:
    sys.path.insert(0, EXAMPLE_DIR)

import crosslinks  # noqa: E402
import pdh_system  # noqa: E402
import run_blackjax  # noqa: E402
from impjax_toymodels import smc_particles, state_sync, wrapper_impjax  # noqa: E402

DATA = os.path.join(pdh_system.DATA_DIR, "data")
HAVE_DATA = os.path.exists(os.path.join(DATA, crosslinks.CACHE_FILENAME))


@unittest.skipUnless(HAVE_DATA, "Arthur's mzIdentML_tutorial data folder is not present")
class CrosslinkTests(unittest.TestCase):
    def test_residue_pairs_match_arthurs_mapping(self):
        pairs, database = crosslinks.load_database(DATA, pdh_system.FASTA_FILES)
        self.assertEqual(len(pairs), 77)
        composition = collections.Counter((a[0], b[0]) for a, b in pairs)
        self.assertEqual(composition, {("ODP2_BACSU", "ODP2_BACSU"): 35,
                                       ("DLDH1_BACSU", "ODP2_BACSU"): 23,
                                       ("DLDH1_BACSU", "DLDH1_BACSU"): 19})
        self.assertEqual(database.name, crosslinks.PRIDE_ID)

    def test_inexact_sequence_is_refused(self):
        with self.assertRaises(ValueError):
            crosslinks.map_ms_proteins([{"id": "x", "sequence": "MAAA"}], {"M": "MAAB"})


@unittest.skipUnless(HAVE_DATA, "Arthur's mzIdentML_tutorial data folder is not present")
class PdhSystemTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        IMP.random_number_generator.seed(3)
        cls.built, cls.sf, cls.outputs = pdh_system.build_system()
        cls.context = wrapper_impjax.build_log_prob(cls.built, cls.sf)

    def test_sampled_state_is_arthurs_dofs_plus_nuisances(self):
        layout = self.context.layout
        self.assertEqual((layout.n_rigid_bodies, layout.n_beads, layout.n_nuisances), (3, 11, 2))
        self.assertEqual(layout.flat_size, 56)
        # Step sizes inherited from the NormalMovers PMI created: sigma 0.5, psi 0.1.
        self.assertEqual(sorted(layout.nuisances.step_sizes.tolist()), [0.1, 0.5])
        fixed = {int(rb.get_particle_index()) for rb in self.built.fixed_rigid_bodies}
        sampled = {int(rb.rigid_body.get_particle_index()) for rb in layout.rigid_bodies}
        self.assertEqual(len(fixed), 1)
        self.assertFalse(fixed & sampled)

    def test_jax_equals_cpu_up_to_the_excluded_volume_constant(self):
        """Two random states: the JAX - CPU gap is the same constant at both."""
        log_prob = jax.jit(self.context.log_likelihood_fn)
        theta = state_sync.extract(self.built, self.context.layout)
        rng = np.random.default_rng(0)
        gaps = []
        for _ in range(2):
            trial = dict(theta)
            trial["translations"] = theta["translations"] + rng.normal(0, 5, theta["translations"].shape)
            trial["bead_coords"] = theta["bead_coords"] + rng.normal(0, 5, theta["bead_coords"].shape)
            trial["nuisances"] = np.array([rng.uniform(1, 20), rng.uniform(0.05, 0.4)])
            jax_score = -float(log_prob(jax.tree_util.tree_map(np.asarray, trial)))
            state_sync.apply(trial, self.context.layout, self.built)
            gaps.append(jax_score - self.sf.evaluate(False))
        self.assertGreater(gaps[0], 100.0)  # the intra-rigid-body EV pairs
        self.assertAlmostEqual(gaps[0], gaps[1], delta=0.5)  # float32 at ~1e5 scores

    def test_split_adds_up_to_the_replica_exchange_function(self):
        IMP.random_number_generator.seed(3)
        built, likelihood_sf, prior_sf, _ = pdh_system.build_split()
        IMP.random_number_generator.seed(3)
        _, full_sf, _ = pdh_system.build_system()
        self.assertAlmostEqual(likelihood_sf.evaluate(False) + prior_sf.evaluate(False),
                               full_sf.evaluate(False), places=6)
        self.assertEqual([r.get_name() for r in likelihood_sf.get_restraints()],
                         ["CrossLinkingMassSpectrometryRestraint_Data"])

    def test_run_blackjax_defaults_match_imp_move_budget(self):
        """run_blackjax.py defaults to random_scan with IMP-sized step scales and
        multi-sweep MCMC budgets per SMC step."""
        import argparse
        # Parse with only --output-dir required
        parser_check = []
        orig_run_chains = run_blackjax.run_chains
        try:
            run_blackjax.run_chains = lambda args: (
                parser_check.append(args) or {
                    "directories": [],
                    "elapsed": type("E", (), {"wall_time": 0.0, "cpu_time": 0.0})(),
                    "best_log_prob": 0.0,
                }
            )
            run_blackjax.main(["--output-dir", "/tmp/unused_pdh_test", "--quiet"])
        finally:
            run_blackjax.run_chains = orig_run_chains
        args = parser_check[0]
        self.assertEqual(args.proposal_scheme, "random_scan")
        self.assertAlmostEqual(args.sigma_rotation, 0.2)
        self.assertAlmostEqual(args.sigma_translation, 2.0)
        self.assertAlmostEqual(args.sigma_bead, 4.0)
        self.assertAlmostEqual(args.nuisance_step_scale, 1.0)
        self.assertEqual(args.n_mcmc_steps, 160)
        self.assertEqual(args.score_batch_size, smc_particles.DEFAULT_SCORE_BATCH_SIZE)


if __name__ == "__main__":
    unittest.main()
