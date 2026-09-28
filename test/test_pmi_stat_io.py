"""Unit tests for pmi_stat_io.py: PMI v2 stat files written for BlackJAX runs.

The contract is "IMP's analysis tools read it exactly as they read a
ReplicaExchange stat file", so the checks are on that format: a
STAT2HEADER line mapping field indexes to names, then one dict per frame
carrying the fields PMI_analysis requires (Total_Score, MonteCarlo_Nframe,
rmf_file, rmf_frame_index), with Total_Score equal to IMP's CPU score of
the frame's state.
"""

import ast
import os
import tempfile
import unittest

import jax
import numpy as np

from impjax_toymodels import dof_layout, state_sync, wrapper_impjax
from impjax_toymodels.pmi_stat_io import PmiStatWriter
from toy_fixture import build_crosslink_toy_system


class RestraintOutput:
    """Minimal PMI output object: reports one restraint's score, as PMI restraints do."""

    def __init__(self, restraint, label):
        self.restraint = restraint
        self.label = label

    def get_output(self):
        return {f"{self.label}_Score": str(self.restraint.evaluate(False))}


def read_stat2(path):
    """Parse a v2 stat file into (field names by index, list of frame dicts by name)."""
    with open(path) as handle:
        lines = handle.readlines()
    header = ast.literal_eval(lines[0])
    assert "STAT2HEADER" in header
    names = {k: v for k, v in header.items() if not str(k).startswith("STAT2HEADER")}
    frames = [{names[k]: v for k, v in ast.literal_eval(line).items()} for line in lines[1:]]
    return names, frames


class PmiStatWriterTests(unittest.TestCase):
    def setUp(self):
        self.built, self.sf, _, _ = build_crosslink_toy_system()
        self.layout = dof_layout.build(self.built)
        self.outputs = [RestraintOutput(r, f"R{i}") for i, r in enumerate(self.sf.get_restraints())]
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "stat.0.out")

    def tearDown(self):
        self.tmp.cleanup()

    def test_header_has_the_fields_pmi_analysis_reads(self):
        PmiStatWriter(self.path, self.outputs, self.built.model, "rmfs/0.rmf3",
                      extra_fields=("BlackJAX_Lambda",))
        names, frames = read_stat2(self.path)
        for field in ("Total_Score", "MonteCarlo_Nframe", "rmf_file", "rmf_frame_index",
                      "BlackJAX_Lambda", "R0_Score"):
            self.assertIn(field, names.values())
        self.assertEqual(frames, [])

    def test_frames_record_cpu_total_score_and_rmf_index(self):
        writer = PmiStatWriter(self.path, self.outputs, self.built.model, "rmfs/0.rmf3",
                               extra_fields=("BlackJAX_Lambda",))
        theta = state_sync.extract(self.built, self.layout)
        expected = []
        for frame in range(3):
            theta["translations"] = theta["translations"] + 2.0
            theta["nuisances"] = theta["nuisances"] * 1.1
            state_sync.apply(theta, self.layout, self.built)
            expected.append(self.sf.evaluate(False))
            writer.write(frame, 10 * frame, BlackJAX_Lambda=0.5 * frame)
        _, frames = read_stat2(self.path)
        self.assertEqual(len(frames), 3)
        for frame, (row, score) in enumerate(zip(frames, expected)):
            self.assertAlmostEqual(float(row["Total_Score"]), score, places=6)
            self.assertEqual(int(row["rmf_frame_index"]), frame)
            self.assertEqual(int(row["MonteCarlo_Nframe"]), 10 * frame)
            self.assertEqual(row["rmf_file"], "rmfs/0.rmf3")
            self.assertAlmostEqual(float(row["BlackJAX_Lambda"]), 0.5 * frame)

    def test_undeclared_extra_field_is_rejected(self):
        writer = PmiStatWriter(self.path, self.outputs, self.built.model, "rmfs/0.rmf3")
        with self.assertRaises(KeyError):
            writer.write(0, 0, BlackJAX_Lambda=1.0)

    def test_run_sampling_writes_a_pmi_stat_file_end_to_end(self):
        rmf_path = os.path.join(self.tmp.name, "0.rmf3")
        positions, log_probs, _ = wrapper_impjax.run_sampling(
            self.built, self.sf, jax.random.PRNGKey(0), n_steps=20, burnin=5, thin=5,
            rmf_path=rmf_path, output_objects=self.outputs, pmi_stat_path=self.path,
            verbose=False)
        _, frames = read_stat2(self.path)
        self.assertEqual(len(frames), len(positions))
        self.assertEqual([int(f["MonteCarlo_Nframe"]) for f in frames], [5, 10, 15])
        # The PMI Total_Score is IMP's CPU score: minus the JAX log-posterior,
        # up to the flat prior (zero) -- this system has no JAX-offset restraint.
        np.testing.assert_allclose([-float(f["Total_Score"]) for f in frames], log_probs,
                                   rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
