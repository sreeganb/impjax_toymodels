#!/usr/bin/env python
"""Arthur's trajectory analysis, runnable on any sampler's output.

A copy of examples/mzIdentML_tutorial/analysis/run_analysis_trajectories.py
with the analysis itself unchanged -- the same PMI_analysis
AnalysisTrajectories calls in the same order, the same crosslink distance
cutoffs (BS3 27, EDC 16, SDA 25 A), HDBSCAN on the same two score terms
(EV_sum, XLs_sum). Only the hard-coded paths became arguments: Arthur's
script reads PMI_analysis from his home directory and the trajectories from
argv[1].

Every sampler in this example writes `<sampler>/run_<id>/output/stat.0.out`
+ `rmfs/0.rmf3` in ReplicaExchange's format, so this runs as-is on
imp_rex/, rmh_chains/, smc_adaptive/, ...:

    python analysis/run_analysis_trajectories.py out/imp_rex \\
        --pmi-analysis ~/git/PMI_analysis/pyext/src

Requires PMI_analysis's dependencies (pandas, matplotlib, hdbscan,
scikit-learn) in the Python running it. Results land in
<top_dir>/analysis/ exactly where Arthur's script puts them.
"""

import argparse
import glob
import os
import sys


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("top_dir", help="directory holding run_*/output/ trajectories")
    parser.add_argument("--pmi-analysis", default=os.path.expanduser("~/git/PMI_analysis/pyext/src"),
                        help="PMI_analysis's pyext/src directory")
    parser.add_argument("--nproc", type=int, default=10, help="Arthur's value")
    parser.add_argument("--cluster-on", nargs="+", default=["EV_sum", "XLs_sum"],
                        help="score terms HDBSCAN clusters on (Arthur's: EV_sum XLs_sum; the "
                             "jax_notebook variant has no excluded volume, so use XLs_sum)")
    parser.add_argument("--no-clustering", action="store_true",
                        help="stop after the score/crosslink/psi statistics (HDBSCAN needs "
                             "enough good-scoring models to find a cluster)")
    args = parser.parse_args(argv)

    sys.path.append(args.pmi_analysis)
    from analysis_trajectories import AnalysisTrajectories

    top_dir = os.path.abspath(args.top_dir)
    analysis_dir = os.path.join(top_dir, "analysis") + "/"
    os.makedirs(analysis_dir, exist_ok=True)

    dir_head = "run_"
    out_dirs = sorted(glob.glob(os.path.join(top_dir, dir_head + "*", "output") + "/"))
    if not out_dirs:
        raise SystemExit(f"no {dir_head}*/output/ directories under {top_dir}")
    # PMI_analysis splits processes over runs; never ask for more than there are.
    nproc = max(1, min(args.nproc, len(out_dirs)))

    # --- Arthur's analysis, unchanged from here ---
    XLs_cutoffs = {"BS3": 27.0, "EDC": 16.0, "SDA": 25.0}

    AT = AnalysisTrajectories(out_dirs, dir_name=dir_head, analysis_dir=analysis_dir, nproc=nproc)
    AT.set_analyze_XLs_restraint(XLs_cutoffs=XLs_cutoffs)
    AT.set_analyze_Connectivity_restraint()
    AT.set_analyze_Excluded_volume_restraint()

    AT.read_stat_files()
    AT.write_models_info()
    AT.get_psi_stats()

    if not args.no_clustering:
        AT.hdbscan_clustering(args.cluster_on)
        AT.summarize_XLs_info()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
