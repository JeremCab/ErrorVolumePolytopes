#!/bin/bash
# =============================================================================
# volratio_jz.slurm — gamma_x (volume ratio on the extended polytope) by Hit-and-Run with
# exact chord fractions, one data point per array task, CHAINS chains on CHAINS cores.
#
# Task table (one line "<model> <idx>"):
#     python scripts/make_volratio_tasks.py --name pilot --set pilot
# Submit (the script prints the exact command):
#     sbatch --array=0-59 --export=ALL,RUN=pilot,TASKS=data/volratio/tasks_pilot.txt \
#            slurms/volratio_jz.slurm
# Resubmitting the same command continues the paused points and skips the finished ones
# (a finished point that the current settings would not have stopped is continued).
#
# Optional variables (--export=ALL,VAR=value,...):
#     BITS="4 8 10 12 16"   SCHEME=mixed|sphere|coord   ROUNDING=none|fit
#     MAXREC=20000          BUDGET_H=19 (stop launching blocks after this; < --time)
#     MINREC_CONST=2000     records per chain before a constant bit-width counts as converged
# CHAINS = --cpus-per-task (default 4; change both with sbatch --cpus-per-task=N).
# =============================================================================
#SBATCH --job-name=volratio
#SBATCH --hint=nomultithread
#SBATCH --account=aik@cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=20:00:00
#SBATCH --output=logs/volratio_%A_%a.out
# no --error: stderr goes to the same file (one log file per task; the project WORK space
# has an inode quota)

module load pytorch-gpu/py3/2.8.0
export PYTHONUSERBASE=$WORK/.local_python
export TMPDIR=$JOBSCRATCH
# one BLAS thread per chain process (the chains are the parallelism)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ROOT=$WORK/ErrorVolumePolytopes
cd "$ROOT" || exit 1
mkdir -p logs

: "${RUN:?set RUN (experiment name) with --export=ALL,RUN=...}"
: "${TASKS:?set TASKS (task table) with --export=ALL,TASKS=...}"
: "${BITS:=4 8 10 12 16}" ; : "${SCHEME:=mixed}" ; : "${ROUNDING:=none}"
: "${MAXREC:=20000}" ; : "${BUDGET_H:=19}" ; : "${MINREC_CONST:=2000}"
CHAINS=${SLURM_CPUS_PER_TASK:-4}

LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKS")
[ -z "$LINE" ] && { echo "[ABORT] task $SLURM_ARRAY_TASK_ID is not in $TASKS"; exit 1; }
MODEL=$(echo "$LINE" | cut -d' ' -f1); IDX=$(echo "$LINE" | cut -d' ' -f2)
echo "[INFO] run=$RUN model=$MODEL idx=$IDX chains=$CHAINS bits=($BITS) scheme=$SCHEME rounding=$ROUNDING"

srun python -u scripts/volratio_point.py \
    --model "$MODEL" --idx "$IDX" --run "$RUN" \
    --bits $BITS --chains "$CHAINS" --scheme "$SCHEME" --rounding "$ROUNDING" \
    --max-records "$MAXREC" --min-records-constant "$MINREC_CONST" --time-budget-h "$BUDGET_H"
