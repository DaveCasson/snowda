#!/bin/bash
#SBATCH --account=ees250064
#SBATCH --partition=shared
#SBATCH -J ross_calib
#SBATCH -o /home/x-dcasson/GitRepos/snowda/calibration/ross_lumped/logs/%x-%j.out
#SBATCH -e /home/x-dcasson/GitRepos/snowda/calibration/ross_lumped/logs/%x-%j.err
#SBATCH -N 1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1896M
#SBATCH --time=2-00:00:00

# SUMMA develop's own DDS calibration of Ross (lumped), coupled mizuRoute.
# One search: rank 0 coordinates, the other ranks run trials.
#
# Running this script submits it. The workload starts only inside the job.
#   calibration/ross_lumped/run_calibration_anvil.sh smoke   # 48 trials, 8 ranks, 2 h
#   calibration/ross_lumped/run_calibration_anvil.sh full    # n_samples from the TOML
#
# Inputs:  model + observations from this repo, forcing from the Anvil project space.
# Outputs: $SCRATCH_ROOT/<mode>_<jobid>/ (state, trial output, calibration NetCDF, log).

set -euo pipefail

REPO=/home/x-dcasson/GitRepos/snowda
EXE=/home/x-dcasson/GitRepos/summa/bin/summa_sundials_mizuroute_opt.exe
CALIB=$REPO/calibration/ross_lumped
CONFIG=$CALIB/ross_lumped_dds.toml
COLD_STATE=$REPO/models/ross_lumped/states/coldState.nc
SCRATCH_ROOT=/anvil/scratch/x-dcasson/snowda/calibration/ross_lumped

MODE="${1:-full}"
case "$MODE" in
  smoke) N_SAMPLES=48 ;;
  full)  N_SAMPLES="" ;;
  *) echo "Usage: $0 [smoke|full]" >&2; exit 1 ;;
esac

mkdir -p "$CALIB/logs"

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Submitting $(basename "$0") ($MODE)"
  if [[ "$MODE" == smoke ]]; then
    exec sbatch -J ross_calib_smoke --ntasks=8 --time=02:00:00 "$0" "$MODE"
  fi
  exec sbatch "$0" "$MODE"
fi


module load gcc/14.2.0 openmpi/4.1.6 openblas/0.3.27 netcdf-c/4.9.2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMPI_MCA_btl='^openib'

RUN_DIR=$SCRATCH_ROOT/${MODE}_${SLURM_JOB_ID}
mkdir -p "$RUN_DIR/state" "$RUN_DIR/work" "$RUN_DIR/results"
cp "$COLD_STATE" "$RUN_DIR/state/coldState.nc"

# Render the config into the run folder.
sed "s|@RUN_DIR@|$RUN_DIR|g" "$CONFIG" > "$RUN_DIR/config.toml"
if [[ -n "$N_SAMPLES" ]]; then
  sed -i "s|^n_samples *=.*|n_samples = $N_SAMPLES|" "$RUN_DIR/config.toml"
fi
cp "$REPO/calibration/ross_lumped/trialParams_calib.nc" "$RUN_DIR/"
{
  echo "job: $SLURM_JOB_ID  mode: $MODE  ranks: $SLURM_NTASKS  host: $(hostname)  start: $(date -u +%FT%TZ)"
  echo "snowda: $(git -C "$REPO" rev-parse HEAD) $(git -C "$REPO" status --porcelain | wc -l) uncommitted"
  echo "summa:  $(git -C "$(dirname "$(dirname "$EXE")")" rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "exe:    $EXE"
} > "$RUN_DIR/provenance.txt"
cat "$RUN_DIR/provenance.txt"
grep -E "^n_samples|^start_time|^end_time|^start_date|^end_date" "$RUN_DIR/config.toml"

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
