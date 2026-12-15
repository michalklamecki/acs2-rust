#!/bin/bash
set -euo pipefail
operations=$1
root=$2
assignment=$3
export GRID_LAUNCH_MARKER="$root/logs/launched-$SLURM_JOB_ID"
if test "$SLURM_JOB_PARTITION" = lem-cpu-normal; then
    for attempt in 1 2 3; do
        srun --cpu-bind=cores python3 -B "$operations/grid_launch.py" "$root" "$assignment" "$SLURM_ARRAY_TASK_ID" && exit 0
        test -e "$GRID_LAUNCH_MARKER" && break
        sleep "${GRID_LAUNCH_PAUSE:-30}"
    done
fi
python3 -B "$operations/grid_failure.py" "$root" "$assignment" "$SLURM_ARRAY_TASK_ID"
exit 1
