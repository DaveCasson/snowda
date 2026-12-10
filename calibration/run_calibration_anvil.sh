#!/bin/bash
#SBATCH --account=ees250064
#SBATCH --partition=shared
#SBATCH -J snowda_calib
#SBATCH -o /home/x-dcasson/GitRepos/snowda/calibration/logs/%x-%j.out
#SBATCH -e /home/x-dcasson/GitRepos/snowda/calibration/logs/%x-%j.err
#SBATCH -N 1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1896M
#SBATCH --time=2-00:00:00

# SUMMA develop's own DDS calibration, coupled mizuRoute, for one case.
# All cases share calibration/dds_template.toml; only the case's own input
# locations differ (table below). One search: rank 0 coordinates, the other
# ranks run trials. Every case gets the same rank count, since the worker
# count changes the asynchronous DDS proposals.
#
# Running this script submits it. The workload starts only inside the job.
#   calibration/run_calibration_anvil.sh <case> smoke   # 48 trials, 8 ranks, 2 h
#   calibration/run_calibration_anvil.sh <case> full    # n_samples from the template
#   <case>: ross_lumped | ross_distributed | chena_lumped | chena_distributed
#
# Submit all four full runs:
#   for c in ross_lumped ross_distributed chena_lumped chena_distributed; do
#     calibration/run_calibration_anvil.sh $c full; done
#
# Inputs:  model + observations from this repo, forcing from the Anvil project space.
# Outputs: $SCRATCH_ROOT/<case>/<mode>_<jobid>/ (state, trial output, calibration NetCDF, log).

set -euo pipefail

REPO=/home/x-dcasson/GitRepos/snowda
EXE=/home/x-dcasson/GitRepos/summa/bin/summa_sundials_mizuroute_opt.exe
TEMPLATE=$REPO/calibration/dds_template.toml
FORCING_ROOT=/anvil/projects/x-ees240082/users/dcasson/gpep/yrb/prod_complete/prod_complete
SCRATCH_ROOT=/anvil/scratch/x-dcasson/snowda/calibration

CASE="${1:-}"
MODE="${2:-full}"
case "$CASE" in
  ross_lumped)       FORCING_DIR=ross_summa;              OBS_FILE=ross_daily_flow_observations.nc ;;
  ross_distributed)  FORCING_DIR=ross_distributed_summa;  OBS_FILE=ross_daily_flow_observations.nc ;;
  chena_lumped)      FORCING_DIR=chena_summa;             OBS_FILE=chena_daily_flow_observations.nc ;;
  chena_distributed) FORCING_DIR=chena_distributed_summa; OBS_FILE=chena_daily_flow_observations.nc ;;
  *) echo "Usage: $0 <ross_lumped|ross_distributed|chena_lumped|chena_distributed> [smoke|full]" >&2; exit 1 ;;
esac
case "$MODE" in
  smoke) N_SAMPLES=48 ;;
  full)  N_SAMPLES="" ;;
  *) echo "Usage: $0 <case> [smoke|full]" >&2; exit 1 ;;
esac

mkdir -p "$REPO/calibration/logs"

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Submitting $(basename "$0") ($CASE, $MODE)"
  if [[ "$MODE" == smoke ]]; then
    exec sbatch -J "calib_${CASE}_smoke" --ntasks=8 --time=02:00:00 "$0" "$CASE" "$MODE"
  fi
  # Distributed domains run every trial over all HRUs, so allow the 4-day
  # shared-partition limit.
  if [[ "$CASE" == *_distributed ]]; then
    exec sbatch -J "calib_${CASE}" --time=4-00:00:00 "$0" "$CASE" "$MODE"
  fi
  exec sbatch -J "calib_${CASE}" "$0" "$CASE" "$MODE"
fi


module load gcc/14.2.0 openmpi/4.1.6 openblas/0.3.27 netcdf-c/4.9.2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMPI_MCA_btl='^openib'

RUN_DIR=$SCRATCH_ROOT/$CASE/${MODE}_${SLURM_JOB_ID}
mkdir -p "$RUN_DIR/state" "$RUN_DIR/work" "$RUN_DIR/results"
cp "$REPO/models/$CASE/states/coldState.nc" "$RUN_DIR/state/coldState.nc"

# Render the shared template into the run folder.
sed -e "s|@CASE@|$CASE|g" \
    -e "s|@FORCING_PATH@|$FORCING_ROOT/$FORCING_DIR/|g" \
    -e "s|@OBS_FILE@|$OBS_FILE|g" \
    -e "s|@RUN_DIR@|$RUN_DIR|g" \
    "$TEMPLATE" > "$RUN_DIR/config.toml"
if [[ -n "$N_SAMPLES" ]]; then
  sed -i "s|^n_samples *=.*|n_samples = $N_SAMPLES|" "$RUN_DIR/config.toml"
fi
if grep -n "@[A-Z_]*@" "$RUN_DIR/config.toml"; then
  echo "Unfilled placeholder in $RUN_DIR/config.toml" >&2; exit 1
fi
cp "$REPO/calibration/$CASE/trialParams_calib.nc" "$RUN_DIR/"
{
  echo "case: $CASE  job: $SLURM_JOB_ID  mode: $MODE  ranks: $SLURM_NTASKS  host: $(hostname)  start: $(date -u +%FT%TZ)"
  echo "snowda: $(git -C "$REPO" rev-parse HEAD) $(git -C "$REPO" status --porcelain | wc -l) uncommitted"
  echo "summa:  $(git -C "$(dirname "$(dirname "$EXE")")" rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "exe:    $EXE"
} > "$RUN_DIR/provenance.txt"
cat "$RUN_DIR/provenance.txt"
grep -E "^case_name|^forcing_path|^obs_file|^n_samples|^start_time|^end_time|^start_date|^end_date" "$RUN_DIR/config.toml"

cd "$RUN_DIR"
set +e
mpirun -np "$SLURM_NTASKS" "$EXE" \
  -c "$RUN_DIR/config.toml" \
  --home "$REPO" \
  --persistent-output "$RUN_DIR/results" \
  > "$RUN_DIR/calibration.log" 2>&1
EXIT_CODE=$?
set -e

echo "Calibration log: $RUN_DIR/calibration.log"
tail -n 20 "$RUN_DIR/calibration.log"
echo "Results:"; ls -l "$RUN_DIR/results" "$RUN_DIR/work" | head -30
echo "Finished $(date -u +%FT%TZ) with exit code $EXIT_CODE"
exit $EXIT_CODE
