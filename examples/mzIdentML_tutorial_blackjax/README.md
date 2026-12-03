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
| `doc/blackjax_samplers_imp.tex` / `.pdf` | 15-slide Beamer deck + 6 figures on BlackJAX samplers, gradient failure modes & fixes, frustrated benchmarks, and wrapper architecture |
| `doc/biological_frustrated_examples.md` | Pure-IMP specifications for 4 biological frustrated toy models (flagship: Parallel vs. Anti-Parallel Coiled-Coil 3-Helix Bundle) |
| `AGENT_HANDOFF.md` | Up-to-date agent handoff summary (synced with repo-root `../../HANDOFF.md`) |

Inputs are read from `../mzIdentML_tutorial/data` (not copied), so both
examples model the same data.

## Running

Everything below used the new IMP (develop-bf4cc9f52d) from its build tree:
`source ~/git/imp/build/setup_environment.sh` first.

```bash
# both systems, every sampler, 3 seeds, serially (~30 min each on a laptop CPU)
VARIANT=jax_notebook ./run_comparison.sh out/notebook "1 2 3"
VARIANT=tutorial     ./run_comparison.sh out/tutorial "1 2 3"
python compare_samplers.py out/notebook          # table + figures
python score_parity.py --variant tutorial --output out/parity
python benchmark_gpu.py --variant jax_notebook --output out/bench && python plot_gpu_benchmark.py out/bench

# the same on the CUDA machine (many chains, write only a few)
JAX_PLATFORMS=cuda VARIANT=jax_notebook CHAINS=1024 WRITE_CHAINS=16 PARTICLES=1024 \
    ./run_comparison.sh out/gpu_notebook "1 2 3"
JAX_PLATFORMS=cuda python benchmark_gpu.py --variant jax_notebook --output out/bench \
    --batch-sizes 1 16 256 1024 4096 8192 --chains 1 16 128 1024 2048 4096
```

PMI_analysis (Arthur's analysis) needs `hdbscan`, `scikit-learn` and
**pandas < 3** (pandas 3 hands hdbscan read-only arrays and it crashes).

## Findings

1. **JAX equals IMP's C++ score.** Over 200 random states with psi/sigma varied,
   relative difference <= 2.4e-7 (float32), per restraint group
   (`score_parity.py`). The only difference is a constant 550.33 on the tutorial
   system: IMP's JAX excluded volume also counts pairs inside one rigid body,
   which cancels in every Metropolis ratio and SMC weight. On equilibrated
   BlackJAX frames the gap is 550.327 +/- 0.000 (tutorial) and 0.000 (notebook).
2. **IMP gaps found on the May IMP are fixed upstream** (LogWrapper's JAX export
   summed probabilities; UniformPrior, JeffreysRestraint, NuisanceScoreState had
   none). `imp_jax_compat` still patches older IMPs and steps aside on new ones.
3. **With `use_jax=True`, PMI's stat-file Total_Score is the JAX score**, so it
   includes the 550 excluded-volume offset (IMP's JAX REX on the tutorial system
   reports ~630 where C++ reports ~80). Worth raising with Ben: PMI_analysis would
   compare such runs on a different scale.
4. **PMI's `set_psi_is_sampled` / `set_sigma_is_sampled` are no-ops after the
   restraint is constructed** (the nuisances already exist, sampled).
5. **The psi -> 0.5 basin.** A crosslink's probability is
   `psi (1 - p_d) + (1 - psi) p_d`; as psi -> 0.5 it tends to 0.5 for any
   distance, the data stop constraining the structure, and that basin has far
   more configurational volume than the "data explained" one.
6. **The proposal decides whether a sampler leaves that basin.** A joint
   proposal (every one of the 56 parameters per step, steps shrunk to keep
   acceptance) never does. A random-scan proposal (one rigid body, bead or
   nuisance per step, IMP-sized steps; `proposal_scheme="random_scan"`, still
   plain `blackjax.rmh`) does on the notebook system -- see below.

## Results (laptop CPU, Apple silicon, IMP develop-bf4cc9f52d, JAX 0.11.2)

### Arthur's notebook system (crosslinks + psi/sigma only), 3 seeds

| sampler | wall s / seed | best | median kept | psi | sigma (A) | XLs satisfied |
|---|---|---|---|---|---|---|
| IMP REX, C++ (5000 frames) | 23-25 | 15.6-24.9 | 34.5-38.1 | 0.041-0.042 | 10.9 | 0.745-0.749 |
| IMP REX, IMP's JAX MC (1000 frames) | 28-36 | 16.6-41.2 | 25.7-51.5 | 0.025-0.112 | 10.7-11.0 | 0.69-0.76 |
| **BlackJAX RMH, 16 chains, random scan** | **14** | 17.3-19.2 | **32.8-33.5** | **0.037-0.039** | **10.9** | **0.75** |
| BlackJAX RMH, 1 chain, random scan | 17 | 23.6 | 31.8 | 0.038 | 10.6 | 0.75 |
| BlackJAX tempered SMC, random scan | 25 | 23-43 | 39-59 | 0.08-0.15 | 10.4-10.7 | 0.67-0.72 |
| BlackJAX adaptive SMC, random scan | 28-30 | 47-55 | 61-65 | 0.17-0.25 | 9.3-10.0 | 0.58-0.65 |
| BlackJAX RMH, 16 chains, joint proposal | 12-13 | 42-43 | 79-84 | 0.38-0.41 | 5.3-6.4 | 0.42-0.46 |

The RMH chains with random scan reproduce replica exchange's posterior
(psi, sigma, crosslink satisfaction) on every seed; Arthur's HDBSCAN finds
their best cluster at Total_Score 25.5 (C++ REX 36.1, IMP JAX REX 25.1). SMC
is close but not there: with random scan, 200 mutation steps per temperature
move each of the 16 blocks only ~12 times.

### The full tutorial system (connectivity + excluded volume + crosslinks), 3 seeds

| sampler | wall s / seed | best | median kept | psi | XLs satisfied |
|---|---|---|---|---|---|
| IMP REX, C++, annealing on (5000 frames) | 51-55 | **50-56** | 69-79 | 0.28-0.39 | **0.42-0.50** |
| IMP REX, C++, annealing off (seed 1) | 57 | 41 | 61 | 0.19 | 0.54 |
| IMP REX, IMP's JAX MC (1000 frames) | 75-102 | ~73-80 (+550 offset) | | 0.44-0.46 | 0.36-0.38 |
| BlackJAX RMH chains, random scan | 40-62 | 66-75 | 84-86 | 0.45 | 0.37 |
| BlackJAX SMC (both), random scan | 87-129 | 77-81 | 84-87 | 0.45-0.46 | 0.36-0.37 |

**Open question.** Here only IMP's C++ Monte Carlo leaves the psi ~ 0.45 basin.
It does so as one discrete event (seed 1: around step 18k, psi 0.44 -> 0.08,
crosslink score 80 -> 48) in all four of its runs, and without annealing too,
so tempering is not why. The target is identical (frame-by-frame JAX - C++ gap
constant to 1e-3), acceptance is comparable (BlackJAX 35-60 %, IMP's movers
36-64 %), and IMP-matched step sizes did not change it. What is left is the
kernel itself -- IMP moves uniform-in-ball and cycles movers in a fixed order;
whether that, or something else, matters is the next experiment (start IMP's
Monte Carlo from a stuck BlackJAX state, and BlackJAX from an escaped one).

### Single-chain cost and throughput (notebook system, CPU)

| implementation | us / step |
|---|---|
| IMP C++ MC (one mover per step; OpenMP-threaded in this build) | 6.3 |
| IMP's JAX MC, as PMI calls it (10 steps per call) | 317 (Arthur: 304-315) |
| IMP's JAX MC, 1000 steps per call | 50 |
| BlackJAX RMH, one `lax.scan` (fused) | 46 |
| BlackJAX RMH, Python loop with a host sync per step | 3,758 |

On-device chains peak at ~378k chain-steps/s (512 chains) against 158k
steps/s for one C++ replica. Steps are not equal work (an IMP step moves one
of 16 movers; a joint BlackJAX step moves all), and eight C++ replicas on
eight cores would still be faster on this CPU -- as in Arthur's numbers, the
case for JAX rests on the GPU, which still has to be measured.
