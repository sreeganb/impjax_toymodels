# mzIdentML PDH E2/E3 on BlackJAX samplers

Arthur Zalevsky's IMP tutorial system (`../mzIdentML_tutorial/`), B. subtilis
pyruvate dehydrogenase E2 (ODP2_BACSU) + E3 (DLDH1_BACSU), crosslinking-MS
from PRIDE PXD035508 and AlphaFold models, sampled by this package's BlackJAX
samplers **and** by Arthur's IMP replica-exchange protocol, then analysed by
**Arthur's own analysis script** for every sampler.

## What Arthur's folder contains (and does not)

* `modeling/modeling.py`: PMI BuildSystem from `topology.txt`, E3 fixed, E2 as
  three rigid domains + two flexible linkers, connectivity + excluded volume +
  Bayesian crosslink restraint with **sampled psi and sigma**, IMP replica
  exchange with simulated annealing, IHM mmCIF output.
* `analysis/run_analysis_trajectories.py`: PMI_analysis `AnalysisTrajectories`
  (score equilibration, crosslink satisfaction with SDA 25 A, psi statistics,
  HDBSCAN on EV_sum/XLs_sum).
* **No JAX code, no CPU-vs-JAX benchmark, and no results** are in the folder.
  `modeling/.modeling.py.swp` is a stale vim swap file, not part of the tutorial.

## Arthur's JAX benchmark (separate from the folder)

His JAX numbers come from a Colab notebook, `imp_mzidentml_jax.ipynb`, and a
report to Ben Webb (IMP nightly 20260921.develop.9bd20857cd, JAX 0.11.2,
2x Xeon 4214R + RTX A4000). Three things to know before comparing:

* **It benchmarks IMP's own sampler**, `ReplicaExchange(use_jax=True)` --
  IMP.core.MonteCarlo compiled to JAX -- plus prototype patches outside IMP
  ("fused step", compact arrays, vmapped chains, many replica-exchange ladders
  on one GPU). No BlackJAX.
* **It is a different system from the tutorial.** The notebook comments out the
  connectivity and excluded-volume restraints and turns simulated annealing
  off: crosslinks + PMI's psi/sigma priors only, same representation and DOFs.
  That is why it reaches Total_Score ~27. Here it is
  `pdh_system.build_system(variant="jax_notebook")` / `--variant jax_notebook`.
* **Its units are IMP Monte Carlo steps**, each moving ONE of the ~15 movers
  (SerialMover) and rescoring. A BlackJAX RMH step proposes every degree of
  freedom at once. Steps/s is therefore not comparable across the two;
  score evaluations/s (throughput) and score vs wall-clock time (convergence)
  are.

His IMP build already had JAX exports for LogWrapper, UniformPrior,
JeffreysRestraint and NuisanceScoreState (upstream since 2026-08-15/20), so
his JAX MC sampled the correct posterior; `impjax_toymodels.imp_jax_compat`
is only needed on older IMPs and steps aside on newer ones.

## Files here

| file | what it does |
|---|---|
| `pdh_system.py` | Arthur's system, parameter for parameter (harness system protocol: `--system pdh_system`) |
| `crosslinks.py` | the 77 crosslinks from Arthur's JSON cache (identical to his pyHMMER mapping; no pyhmmer needed) |
| `run_imp_rex.py` | Arthur's replica-exchange protocol (`--use-jax`: IMP's own JAX MC -- see below) |
| `run_blackjax.py` | `rmh`, `rmh_chains`, `smc_tempered`, `smc_adaptive` into the same `run_<id>/output/` layout |
| `analysis/run_analysis_trajectories.py` | Arthur's analysis, unchanged except that paths are arguments |
| `run_comparison.sh` | every sampler, every seed, serially, then Arthur's analysis on each |
| `compare_samplers.py` | summary table + figures across samplers, from the stat files |
| `benchmark_gpu.py` | throughput vs batch size / number of chains, GPU utilization and memory |

Inputs are read from `../mzIdentML_tutorial/data` (not copied), so both
examples model the same data.

## Running

```bash
# everything, serially (about 20 minutes on a laptop CPU with the defaults)
PYTHONPATH=<dir with hdbscan+sklearn> ./run_comparison.sh out/cpu "1 2 3"
python compare_samplers.py out/cpu

# the GPU comparison, on the CUDA machine
JAX_PLATFORMS=cuda ./run_comparison.sh out/gpu "1 2 3"
JAX_PLATFORMS=cuda python benchmark_gpu.py --output out/bench
JAX_PLATFORMS=cpu  python benchmark_gpu.py --output out/bench
```

PMI_analysis (Arthur's analysis) needs `hdbscan` and `scikit-learn`, which the
`imp` conda env does not have.

## Things this example found

1. **IMP's JAX export mis-scores every PMI crosslink restraint.** PMI wraps the
   crosslinks in `IMP.isd.LogWrapper`, which has no JAX export of its own and
   inherits `RestraintSet`'s: it returns the *sum of crosslink probabilities*
   instead of `-sum log p` (18.8 vs 142.6 on this system). Sampling it would push
   crosslinks apart. `IMP.isd.UniformPrior` and `JeffreysRestraint` (PMI's psi and
   sigma priors) have no JAX export at all. `impjax_toymodels.imp_jax_compat`
   supplies correct ones (the wrapper installs them); with it the whole restraint
   set matches IMP's CPU score term by term, apart from the known constant
   intra-rigid-body excluded-volume offset (550.3 here), which cancels in every
   Metropolis ratio and SMC weight. This should be fixed upstream in IMP.isd.
2. **IMP's own JAX Monte Carlo cannot sample this system** (`run_imp_rex.py
   --use-jax`): `IMP.isd.NuisanceScoreState`, created for every ISD nuisance, has
   no JAX implementation. The BlackJAX path is unaffected -- it handles nuisance
   bounds as the target's support and rigid bodies through its own expansion map.
3. **psi and sigma are now sampled** by the BlackJAX samplers, as in Arthur's
   run (`impjax_toymodels.nuisances`).
4. **PMI's `set_psi_is_sampled` / `set_sigma_is_sampled` are no-ops when called
   after the restraint is constructed** (as modeling.py does): the nuisances
   already exist, sampled. Harmless for Arthur (he wants them sampled), but it
   means fixing psi needs `pdh_system.build_system(fixed_psi=...)`, which
   un-flags the nuisance itself.
5. **The psi -> 0.5 basin.** A crosslink's probability is
   `psi (1 - p_d) + (1 - psi) p_d`; as psi approaches 0.5 it approaches 0.5 for
   *any* distance, so the data stop constraining the structure, and that basin
   has far more configurational volume than the "data explained" one.
   Within-domain crosslinks (fixed AlphaFold distances) are mostly satisfied
   (catalytic 7/8, E3 13/19 -- E3 is a homodimer, so the rest are plausibly
   inter-subunit); the between-domain ones, which sampling decides, mostly are
   not. Holding psi at 0.05 (the dataset is 2 % PPI-FDR) raises crosslink
   satisfaction from 0.33 to 0.45 with the same sampler and seed.

## Results (laptop CPU, Apple silicon, JAX 0.10.1 on CPU, 3 seeds)

`./run_comparison.sh out/cpu "1 2 3"`, then `python compare_samplers.py out/cpu`.
Scores are IMP CPU `Total_Score` (lower is better); "kept" = second half of
each chain, or the whole SMC population.

| sampler | wall s / seed | best score | median kept | psi | sigma (A) | XLs satisfied |
|---|---|---|---|---|---|---|
| IMP REX, Arthur's protocol, 5000 frames, 1 replica | 72-76 | **50-56** | 69-79 | 0.28-0.39 | 9.7-11.5 | **0.42-0.50** |
| BlackJAX RMH, 1 chain, 20000 steps (Python loop) | 25 | 84 | 89 | 0.47 | 2.5 | 0.35 |
| BlackJAX RMH, 16 on-device chains x 20000 steps | 29-32 | 78-80 | 86-88 | 0.47 | 3.7-4.5 | 0.34-0.35 |
| BlackJAX tempered SMC, 128 particles, 30 steps | 63-68 | 81-83 | 86-88 | 0.47 | 1.8-4.1 | 0.33-0.34 |
| BlackJAX adaptive SMC, 128 particles | 75-87 | 81-85 | 86-88 | 0.47 | 2.1-2.8 | 0.32-0.34 |

**Read honestly:** on this system and this CPU, IMP's replica exchange wins.
Every BlackJAX sampler stalls in the psi ~ 0.47 basin; REX's temperature
ladder (up to 2.5) and large one-mover-at-a-time moves (4 A, 0.3 rad) carry it
out to lower psi and better crosslink satisfaction. The posteriors are the same
(checked term by term), so REX's models are also better under the BlackJAX
target: this is a mixing gap in how the BlackJAX kernels are configured here,
not a scoring difference. With IMP's own nuisance step sizes
(`--nuisance-step-scale 1`) sigma matches REX (11.7 A) but psi does not move,
so the missing ingredient is large, blocked structural moves and/or tempering
the structure too, not the nuisance step.

What the on-device driver buys: 16 chains x 20000 steps cost 30 s against 25 s
for one Python-loop chain of the same length -- ~13x the sampling throughput on
the same CPU, before any GPU. Whether a GPU turns that into a win over REX is
what `benchmark_gpu.py` measures; it has not been run on a GPU yet.

Arthur's analysis (`out/cpu/<sampler>/analysis/`) agrees: HDBSCAN finds a
good-scoring cluster at Total_Score 64 (XLs_sum 62) for REX, and at 86 for
the RMH chains; the SMC and single-chain runs give only the noise cluster.

## Next steps

* Blocked, IMP-like proposals: alternate `rigid` / `beads` / `nuisances`
  kernels (each still `blackjax.rmh`; a composition of MH kernels keeps the
  target), with IMP-sized rigid-body steps.
* Temper the whole posterior (or add a replica ladder over chains) rather than
  the crosslink likelihood only.
* Run `run_comparison.sh` and `benchmark_gpu.py` on the CUDA machine.
