#!/usr/bin/env python
"""Arthur's IMP replica-exchange protocol on the PDH system -- the baseline.

Runs IMP.pmi.macros.ReplicaExchange with exactly the settings of
examples/mzIdentML_tutorial/modeling/modeling.py (simulated annealing
between 1.0 and 2.5 -- 200 frames cold, 20 hot -- replica-exchange ladder
1.0-2.5, 10 Monte Carlo steps per frame, 10 best-scoring PDBs kept), on the
system pdh_system.py builds, into the directory layout Arthur's analysis
expects:

    <output-dir>/run_<seed>/output/stat.<replica>.out
    <output-dir>/run_<seed>/output/rmfs/<replica>.rmf3
    <output-dir>/run_<seed>/timing.<replica>.json     (added here: wall/CPU s)

--use-jax runs the same protocol through IMP's *own* JAX Monte Carlo
(ReplicaExchange(use_jax=True): IMP.core.MonteCarlo._get_jax_optimizer) --
the "JAX version of IMP", as opposed to this package's BlackJAX samplers.
It needs impjax_toymodels.imp_jax_compat, which this script installs: without
it IMP's JAX export of this system either fails (UniformPrior/Jeffreys have no
JAX code) or mis-scores the crosslinks (LogWrapper).

The one deliberate omission is Arthur's closing step, writing the best model
as an IHM mmCIF for deposition -- it does not affect sampling.

One replica runs in-process. Several replicas need IMP.mpi and an MPI
launcher (`mpirun -np N python run_imp_rex.py ...`), as in
examples/harness/run_imp_rex.py -- run that on the lab machine, never on a
laptop.

    python run_imp_rex.py --frames 2000 --seed 1 --output-dir out/imp_rex
"""

import argparse
import json
import os
import sys
import time

import IMP
import IMP.pmi.macros

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, os.pardir, "harness"))

import pdh_system  # noqa: E402
import run_imp_rex as harness_rex  # noqa: E402  (examples/harness: MPI helpers)
from impjax_toymodels import imp_jax_compat  # noqa: E402

#: Arthur's ReplicaExchange settings, verbatim from modeling.py.
ARTHUR_REX_SETTINGS = dict(
    monte_carlo_temperature=1.0,
    simulated_annealing=True,
    simulated_annealing_minimum_temperature=1.0,
    simulated_annealing_maximum_temperature=2.5,
    simulated_annealing_minimum_temperature_nframes=200,
    simulated_annealing_maximum_temperature_nframes=20,
    replica_exchange_minimum_temperature=1.0,
    replica_exchange_maximum_temperature=2.5,
    number_of_best_scoring_models=10,
    monte_carlo_steps=10,
)

#: imp_mzidentml_jax.ipynb, Arthur's JAX benchmark, differs only in turning
#: simulated annealing off (and in the restraints -- pdh_system's variant).
NOTEBOOK_REX_SETTINGS = dict(ARTHUR_REX_SETTINGS, simulated_annealing=False)


def _settings(variant: str, annealing=None) -> dict:
    """The variant's protocol; `annealing` (True/False) overrides its simulated annealing."""
    settings = dict(NOTEBOOK_REX_SETTINGS if variant == "jax_notebook" else ARTHUR_REX_SETTINGS)
    if annealing is not None:
        settings["simulated_annealing"] = bool(annealing)
    return settings


def run(seed: int, frames: int, output_dir: str, use_jax: bool = False,
        data_dir: str = None, variant: str = "tutorial", annealing=None) -> dict:
    """Build the system from `seed` and run one replica of Arthur's protocol.

    The seed fixes the shuffled starting structure (IMP's RNG, which
    shuffle_configuration draws from) -- pass the same seed to
    run_blackjax.py to start every sampler from the same structure.
    """
    rem = harness_rex.replica_exchange_object()
    replica = rem.get_my_index() if rem is not None else 0
    if use_jax:
        imp_jax_compat.install()

    IMP.random_number_generator.seed(seed)
    built, _, output_objects = pdh_system.build_system(data_dir=data_dir, variant=variant)
    IMP.random_number_generator.seed(seed * 1000 + replica + 1)  # per-replica MC stream

    run_dir = os.path.join(output_dir, f"run_{seed}")
    os.makedirs(run_dir, exist_ok=True)
    wall, cpu = time.perf_counter(), time.process_time()
    IMP.pmi.macros.ReplicaExchange(
        built.model, root_hier=built.root_hier,
        monte_carlo_sample_objects=built.dof.get_movers(),
        output_objects=output_objects,
        replica_exchange_object=rem,
        number_of_frames=frames,
        global_output_directory=os.path.join(run_dir, "output"),
        use_jax=use_jax,
        **_settings(variant, annealing),
    ).execute_macro()
    timing = {"sampler": "imp_rex_jax" if use_jax else "imp_rex", "seed": seed,
              "variant": variant, "imp_version": IMP.get_module_version(),
              "simulated_annealing": _settings(variant, annealing)["simulated_annealing"],
              "replica": replica, "frames": frames,
              "wall_time": time.perf_counter() - wall, "cpu_time": time.process_time() - cpu}
    with open(os.path.join(run_dir, f"timing.{replica}.json"), "w") as handle:
        json.dump(timing, handle, indent=1)
    return timing


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=int, default=2000, help="replica-exchange frames")
    parser.add_argument("--seed", type=int, default=1, help="starting-structure seed")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--use-jax", action="store_true",
                        help="run IMP's own JAX Monte Carlo instead of C++")
    parser.add_argument("--data-dir", default=None, help="override Arthur's data folder")
    parser.add_argument("--variant", choices=pdh_system.VARIANTS, default="tutorial",
                        help="tutorial (modeling.py) or jax_notebook (his JAX benchmark)")
    parser.add_argument("--annealing", choices=("on", "off"), default=None,
                        help="override the variant's simulated annealing (tutorial: on, notebook: off)")
    args = parser.parse_args(argv)
    annealing = None if args.annealing is None else args.annealing == "on"
    timing = run(args.seed, args.frames, args.output_dir, args.use_jax, args.data_dir,
                 args.variant, annealing)
    print(json.dumps(timing))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
