#!/bin/bash
# Launch SuperMimic training in a detached tmux session, using the ACTIVE conda env
# (tmux inherits the environment, so `conda activate supermimic` first).
# Usage: [CPUS=0-23] ./run_train.sh <run_name> [train.py args...]
# CPUS optionally pins the run to cores with taskset.
RUN=${1:-rp1_lafan1_v2}
shift || true
PIN=""
[ -n "${CPUS:-}" ] && PIN="taskset -c $CPUS "
cd "$(dirname "$0")"
mkdir -p "logs/$RUN"
tmux new-session -d -s "$RUN" \
  "$PIN python supermimic/train.py --robot rp1 --log_dir logs/$RUN $* 2>&1 | tee -a logs/$RUN/stdout.log"
echo "tmux session '$RUN' started; attach with: tmux attach -t $RUN"
