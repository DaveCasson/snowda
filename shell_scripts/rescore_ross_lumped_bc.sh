#!/bin/bash
#SBATCH --account=ees250064
#SBATCH -J snowda_ross_bc
#SBATCH -o /home/x-dcasson/GitRepos/snowda/shell_scripts/logs/%x-%j.out
#SBATCH -e /home/x-dcasson/GitRepos/snowda/shell_scripts/logs/%x-%j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --time=0-01:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=dcasson@ucalgary.ca

# Re-score the Ross lumped ESP comparison so the leave-one-out day-of-year
# bias correction is written. The model output is already on scratch; this
# does not rerun SUMMA or mizuRoute.
#
# The open loop is scored first. SIS and SIR look up that folder and apply
# the correction only after its evaluation/evaluation.json exists. If the
# open loop does not finish with bias_corrected true, the other two are
# not started.
#
# Submit from anywhere:
#   sbatch /home/x-dcasson/GitRepos/snowda/shell_scripts/rescore_ross_lumped_bc.sh
#
# Anvil's shared partition gives about 1.9 GB per CPU. The 8 CPUs are for
# that memory; scoring itself is one process. Each ESP case is on the order
# of 15 minutes, longer when the water-year figures are rewritten.

set -euo pipefail

REPO="${SNOWDA_REPO:-/home/x-dcasson/GitRepos/snowda}"
VENV="${SNOWDA_VENV:-/home/x-dcasson/snowda/bin/activate}"
ROOT="/anvil/scratch/x-dcasson/snowda/outputs/ross_lumped_comparison"
OPEN_LOOP="$ROOT/esp_open_loop/20261205T001046Z"
SIS="$ROOT/esp_sis/20261205T011634Z"
SIR="$ROOT/esp_sir/20261205T010854Z"
RESULTS="${SNOWDA_RESULTS:-$REPO/outputs/ross_lumped_comparison}"

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  mkdir -p "$REPO/shell_scripts/logs"
  exec sbatch "$0"
fi

echo "Job started: $(date)"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "CPUs: ${SLURM_CPUS_PER_TASK:-unset}"
echo "Commit: $(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
echo "Open loop: $OPEN_LOOP"
echo "SIS: $SIS"
echo "SIR: $SIR"

source "$VENV"
which python

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg

cd "$REPO/src"

copy_kept_files() {
  local run_dir="$1"
  local case_name keep
  case_name="$(python -c 'import json, sys; print(json.load(open(sys.argv[1])).get("case_name") or "run")' \
    "$run_dir/config.resolved.json")"
  keep="$RESULTS/$case_name/$(basename "$run_dir")"
  mkdir -p "$keep"
  cp -a "$run_dir/provenance.json" "$run_dir/config.resolved.json" "$keep/"
  rm -rf "$keep/evaluation"
  cp -a "$run_dir/evaluation" "$keep/evaluation"
  echo "Copied evaluation to $keep"
}

require_bias_correction() {
  local run_dir="$1"
  python - "$run_dir" "$OPEN_LOOP" <<'PY'
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
reference = Path(sys.argv[2]).resolve()
record = json.loads((run / "evaluation" / "evaluation.json").read_text())
skipped = record.get("bias_correction_skipped")
if record.get("bias_corrected") is not True or skipped is not None:
    sys.exit(f"Bias correction did not run for {run}: {skipped}")
summary_path = run / "evaluation" / "forecast_bc" / "summary.json"
summary = json.loads(summary_path.read_text())
named = Path(summary["bias_correction"]["reference_run_dir"]).resolve()
if named != reference:
    sys.exit(f"{run} reference is {named}, expected {reference}")
factors = run / "evaluation" / "forecast_bc" / "bc_factors.nc"
if not factors.is_file():
    sys.exit(f"Missing {factors}")
low, high = summary["bias_correction"]["factor_range"]
print(f"Bias correction ok: factors {low:.4g} to {high:.4g}, reference {named}")
PY
}

score() {
  local run_dir="$1"
  echo "Evaluating $run_dir"
  python -m snowda.workflows.evaluate_run "$run_dir"
  require_bias_correction "$run_dir"
  copy_kept_files "$run_dir"
}

score "$OPEN_LOOP"

failed=0
for run_dir in "$SIS" "$SIR"; do
  if score "$run_dir"; then
    :
  else
    echo "Evaluation failed: $run_dir" >&2
    failed=1
  fi
done

echo "Job finished: $(date)"
exit "$failed"
