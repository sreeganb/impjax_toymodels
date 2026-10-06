#!/usr/bin/env bash
# Run every sampler on the PDH E2/E3 system, one after another, then
# Arthur's analysis on each. Serial on purpose: jobs sharing a machine would
# distort each other's wall times (and no MPI -- replica exchange runs one
# replica; use examples/harness/run_imp_rex.py under mpirun on the lab
# machine for many).
#
#   ./run_comparison.sh out/cpu "1 2 3"            # this machine's JAX device
#   VARIANT=jax_notebook ./run_comparison.sh out/notebook "1 2 3"   # Arthur's JAX benchmark system
#   JAX_PLATFORMS=cuda CHAINS=1024 WRITE_CHAINS=16 PARTICLES=1024 ./run_comparison.sh out/gpu "1 2 3"
#
# Budgets are set so a laptop CPU finishes in about an hour; the same
# settings on a GPU give the like-for-like comparison. Override any of them
# through the environment, e.g. REX_FRAMES=20000 ./run_comparison.sh ...

set -euo pipefail
OUT=${1:?output directory}
SEEDS=${2:-"1 2 3"}
PY=${PYTHON:-python}
HERE=$(cd "$(dirname "$0")" && pwd)

REX_FRAMES=${REX_FRAMES:-5000}
CHAINS=${CHAINS:-16}
RMH_STEPS=${RMH_STEPS:-20000}
PARTICLES=${PARTICLES:-128}
MCMC_STEPS=${MCMC_STEPS:-50}
PRIOR_STEPS=${PRIOR_STEPS:-4000}
TEMPERED_STEPS=${TEMPERED_STEPS:-30}
VARIANT=${VARIANT:-tutorial}
# IMP's own JAX Monte Carlo (ReplicaExchange(use_jax=True)) as an extra baseline.
IMP_JAX=${IMP_JAX:-1}
REX_JAX_FRAMES=${REX_JAX_FRAMES:-$REX_FRAMES}
# Set RUN_IMP=0 to skip both replica-exchange baselines (e.g. when re-running
# only the BlackJAX side against IMP runs already in $OUT).
RUN_IMP=${RUN_IMP:-1}
# BlackJAX proposal. random_scan moves one rigid body / bead / nuisance per
# step with IMP-sized steps (PMI's max_rb_rot 0.3, max_rb_trans 4, bead 4,
# IMP's nuisance steps) -- what lets the chains reach the low-psi state IMP's
# Monte Carlo finds. PROPOSAL=joint with small sigmas is the old behaviour.
PROPOSAL=${PROPOSAL:-random_scan}
SIGMA_ROT=${SIGMA_ROT:-0.3}
SIGMA_TRANS=${SIGMA_TRANS:-4.0}
SIGMA_BEAD=${SIGMA_BEAD:-4.0}
NUIS_SCALE=${NUIS_SCALE:-1.0}
# On a GPU sample many chains but write only a few (every written frame is
# scored by IMP on the CPU); empty = write all.
WRITE_CHAINS=${WRITE_CHAINS:-}
WRITE_ARGS=${WRITE_CHAINS:+--write-chains $WRITE_CHAINS}
PROPOSAL_ARGS="--proposal-scheme $PROPOSAL --sigma-rotation $SIGMA_ROT --sigma-translation $SIGMA_TRANS --sigma-bead $SIGMA_BEAD --nuisance-step-scale $NUIS_SCALE"

mkdir -p "$OUT"
for seed in $SEEDS; do
  echo "=== seed $seed ==="
  if [ "$RUN_IMP" = 1 ]; then
  $PY "$HERE/run_imp_rex.py" --seed "$seed" --frames "$REX_FRAMES" --variant "$VARIANT" \
      --output-dir "$OUT/imp_rex" > "$OUT/imp_rex_seed$seed.log" 2>&1
  fi
  if [ "$RUN_IMP" = 1 ] && [ "$IMP_JAX" = 1 ]; then
    $PY "$HERE/run_imp_rex.py" --seed "$seed" --frames "$REX_JAX_FRAMES" --variant "$VARIANT" \
        --use-jax --output-dir "$OUT/imp_rex_jax" > "$OUT/imp_rex_jax_seed$seed.log" 2>&1
  fi
  $PY "$HERE/run_blackjax.py" --seed "$seed" --output-dir "$OUT" --quiet --variant "$VARIANT" \
      --samplers rmh_chains smc_adaptive smc_tempered $PROPOSAL_ARGS $WRITE_ARGS \
      --n-chains "$CHAINS" --n-steps "$RMH_STEPS" \
      --n-particles "$PARTICLES" --n-mcmc-steps "$MCMC_STEPS" --target-ess 0.7 \
      --prior-mcmc-steps "$PRIOR_STEPS" --n-temperature-steps "$TEMPERED_STEPS" \
      > "$OUT/blackjax_seed$seed.log" 2>&1
done
# The single-chain, Python-loop RMH: one seed is enough to show what the
# on-device driver buys.
first_seed=${SEEDS%% *}
$PY "$HERE/run_blackjax.py" --seed "$first_seed" --output-dir "$OUT" --quiet --variant "$VARIANT" \
    --samplers rmh --n-steps "$RMH_STEPS" $PROPOSAL_ARGS > "$OUT/rmh_seed$first_seed.log" 2>&1

for sampler in imp_rex imp_rex_jax rmh_chains smc_adaptive smc_tempered rmh; do
  [ -d "$OUT/$sampler" ] || continue
  CLUSTER_ON="EV_sum XLs_sum"
  [ "$VARIANT" = jax_notebook ] && CLUSTER_ON="XLs_sum"   # no excluded volume there
  $PY "$HERE/analysis/run_analysis_trajectories.py" "$OUT/$sampler" --cluster-on $CLUSTER_ON \
      > "$OUT/analysis_$sampler.log" 2>&1 || echo "analysis of $sampler failed; see $OUT/analysis_$sampler.log"
done
echo "done: $OUT"
