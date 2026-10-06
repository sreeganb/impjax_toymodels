#!/usr/bin/env bash
# Run every sampler on the PDH E2/E3 system, one after another, then
# Arthur's analysis on each. Serial on purpose: jobs sharing a machine would
# distort each other's wall times (and no MPI -- replica exchange runs one
# replica; use examples/harness/run_imp_rex.py under mpirun on the lab
# machine for many).
#
#   ./run_comparison.sh out/cpu "1 2 3"            # this machine's JAX device
#   VARIANT=jax_notebook ./run_comparison.sh out/notebook "1 2 3"   # Arthur's JAX benchmark system
#   JAX_PLATFORMS=cuda ./run_comparison.sh out/gpu "1 2 3"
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

mkdir -p "$OUT"
for seed in $SEEDS; do
  echo "=== seed $seed ==="
  $PY "$HERE/run_imp_rex.py" --seed "$seed" --frames "$REX_FRAMES" --variant "$VARIANT" \
      --output-dir "$OUT/imp_rex" > "$OUT/imp_rex_seed$seed.log" 2>&1
  if [ "$IMP_JAX" = 1 ]; then
    $PY "$HERE/run_imp_rex.py" --seed "$seed" --frames "$REX_JAX_FRAMES" --variant "$VARIANT" \
        --use-jax --output-dir "$OUT/imp_rex_jax" > "$OUT/imp_rex_jax_seed$seed.log" 2>&1
  fi
  $PY "$HERE/run_blackjax.py" --seed "$seed" --output-dir "$OUT" --quiet --variant "$VARIANT" \
      --samplers rmh_chains smc_adaptive smc_tempered \
      --n-chains "$CHAINS" --n-steps "$RMH_STEPS" \
      --n-particles "$PARTICLES" --n-mcmc-steps "$MCMC_STEPS" --target-ess 0.7 \
      --prior-mcmc-steps "$PRIOR_STEPS" --n-temperature-steps "$TEMPERED_STEPS" \
      > "$OUT/blackjax_seed$seed.log" 2>&1
done
# The single-chain, Python-loop RMH: one seed is enough to show what the
# on-device driver buys.
first_seed=${SEEDS%% *}
$PY "$HERE/run_blackjax.py" --seed "$first_seed" --output-dir "$OUT" --quiet --variant "$VARIANT" \
    --samplers rmh --n-steps "$RMH_STEPS" > "$OUT/rmh_seed$first_seed.log" 2>&1

for sampler in imp_rex imp_rex_jax rmh_chains smc_adaptive smc_tempered rmh; do
  [ -d "$OUT/$sampler" ] || continue
  $PY "$HERE/analysis/run_analysis_trajectories.py" "$OUT/$sampler" \
      > "$OUT/analysis_$sampler.log" 2>&1 || echo "analysis of $sampler failed; see $OUT/analysis_$sampler.log"
done
echo "done: $OUT"
