#!/bin/bash
# Submits every phase of plan.py at once, chained with afterok; prints "<jobid> <phase>" per line.
# Usage (on n46, from this directory): bash submit_chain.bash <run root>   [env D1_SMALL / D1_FORCE_GATE pass through]
set -euo pipefail
ROOT=$1
mkdir -p "$ROOT/logs"
source /data/apps/miniforge3/25.11.0-1/etc/profile.d/conda.sh
conda activate d1
sub() {  # phase, time limit, dependency job ids (colon separated, may be empty)
  local n; n=$(python -B plan.py --root "$ROOT" --phase "$1" --count)
  local id; id=$(sbatch --parsable --array=0-$((n - 1)) --time="$2" ${3:+--dependency=afterok:$3} \
    --export=ALL,ROOT="$ROOT",PHASE="$1" -J "d1-$1" -o "$ROOT/logs/%x-%A_%a.out" run_phase.sbatch)
  echo "$id $1" >&2
  echo "$id"
}
{
G2=$(sub l2-gen1 00:40:00 "")
G3=$(sub l3-gen1 01:30:00 "")
T2=$(sub l2-gen2 00:40:00 "$G2")
E2=$(sub l2-eval 01:20:00 "$T2")
A2=$(sub l2-analyze 00:20:00 "$E2")
S2=$(sub l2-down 00:50:00 "$T2")
sub l2-down-eval 00:40:00 "$S2" > /dev/null
E3=$(sub l3-eval1 01:00:00 "$G3")
T3=$(sub l3-gen2 01:30:00 "$A2:$E3")
V3=$(sub l3-eval2 01:00:00 "$T3")
sub l3-analyze2 00:20:00 "$V3" > /dev/null
} 2>&1 | tee "$ROOT/job_ids.txt"
