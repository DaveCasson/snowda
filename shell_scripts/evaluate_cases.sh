#!/bin/bash
#SBATCH --account=ees250064
#SBATCH -J snowda_eval
#SBATCH -o /home/x-dcasson/GitRepos/snowda/shell_scripts/logs/%x-%j.out
#SBATCH -e /home/x-dcasson/GitRepos/snowda/shell_scripts/logs/%x-%j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --time=0-06:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=dcasson@ucalgary.ca

# Re-score every finished run under a directory.
#
# A run is a folder that contains provenance.json, laid out as <root>/<run>
# or <root>/<case>/<run>. The search stops there: run folders hold large
# model output, and empty case-name folders are skipped.
#
# One job scores the runs in order. A failure is recorded and the rest still
# run. The job exits non-zero if any run failed. Each ESP case takes on the
# order of 15 minutes. Anvil's shared partition gives about 1.9 GB per CPU;
# the 8 CPUs are for that memory, since scoring itself is one process.
#
#   ./evaluate_cases.sh /anvil/scratch/x-dcasson/snowda/outputs/ross_comparison
#   ./evaluate_cases.sh --dry-run /anvil/scratch/x-dcasson/snowda/outputs/ross_comparison
#   sbatch evaluate_cases.sh /anvil/scratch/x-dcasson/snowda/outputs/ross_comparison
#
# Point this at the model output (scratch), not the copied results in the
# repo. After a successful score, evaluation/, provenance.json and
# config.resolved.json are copied to $SNOWDA_RESULTS/<case_name>/<run folder>,
# the same place run_case.sh keeps them. Scratch is purged.

set -euo pipefail

REPO="${SNOWDA_REPO:-/home/x-dcasson/GitRepos/snowda}"
VENV="${SNOWDA_VENV:-/home/x-dcasson/snowda/bin/activate}"
RESULTS="${SNOWDA_RESULTS:-$REPO/outputs/chena_lumped_comparison}"

discover_runs() {
  local root="$1"
  if [[ -f "$root/provenance.json" ]]; then
    printf '%s\n' "$root"
    return
  fi
  find "$root" -mindepth 2 -maxdepth 3 -name provenance.json -printf '%h\n' | sort -u
}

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

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  DRY_RUN=0
  if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=1
    shift
  fi
  if [[ $# -ne 1 || ! -d "$1" ]]; then
    echo "Usage: $(basename "$0") [--dry-run] <run_root>" >&2
    exit 1
  fi
  ROOT="$(cd "$1" && pwd)"
  mapfile -t RUNS < <(discover_runs "$ROOT")
  if [[ ${#RUNS[@]} -eq 0 ]]; then
    echo "No run directories with provenance.json under $ROOT" >&2
    exit 1
  fi
  SCRIPT="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
  echo "Runs under $ROOT:"
  printf '  %s\n' "${RUNS[@]}"
  if (( DRY_RUN )); then
    echo "sbatch --cpus-per-task=8 $SCRIPT $ROOT"
  else
    echo "Submitting evaluation of ${#RUNS[@]} run(s)"
    mkdir -p "$REPO/shell_scripts/logs"
    sbatch "$SCRIPT" "$ROOT"
  fi
  exit 0
fi

ROOT="$(cd "$1" && pwd)"
mapfile -t RUNS < <(discover_runs "$ROOT")
if [[ ${#RUNS[@]} -eq 0 ]]; then
  echo "No run directories with provenance.json under $ROOT" >&2
  exit 1
fi

echo "Job started: $(date)"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "CPUs: ${SLURM_CPUS_PER_TASK:-unset}"
echo "Root: $ROOT"
echo "Runs: ${#RUNS[@]}"
echo "Commit: $(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"

source "$VENV"
which python

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg

cd "$REPO/src"
failed=0
for run_dir in "${RUNS[@]}"; do
  echo "Evaluating $run_dir"
  if python -m snowda.workflows.evaluate_run "$run_dir"; then
    if [[ -f "$run_dir/config.resolved.json" && -d "$run_dir/evaluation" ]]; then
      copy_kept_files "$run_dir" || failed=1
    else
      echo "Scored $run_dir but left results in place (no resolved config)."
    fi
  else
    echo "Evaluation failed: $run_dir" >&2
    failed=1
  fi
done

echo "Job finished: $(date)"
exit "$failed"
