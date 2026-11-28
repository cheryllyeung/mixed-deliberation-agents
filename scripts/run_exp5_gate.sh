#!/bin/bash
# Exp. 5 comprehension gate (prereg_exp5.md 6), run after the tag exp5-frozen and before the main run.
# 5 new multipliers x 6 configurations x 2 modes = 60 gates of 100 answers (10 passes of the 10 questions).
# Multiplier 1.6 is not run again: its gate is the run of 24 Nov 2026 on the frozen prompts.
#
#   nohup caffeinate -d -i -m -s bash scripts/run_exp5_gate.sh > runs/pilot/exp5_gate_YYYYMMDD.log 2>&1 &
#
# Each gate is one call of `scripts/pilot.py comprehension --multiplier M`, which refuses to run without the tag,
# resumes an interrupted gate to exactly 100 answers and never runs a complete gate again. So this script can be
# started again after an interruption: complete gates are skipped (they print "already has its 100 answers").
# Calls in flight per model: Haiku 8, gpt-oss 4, Qwen 4 (the caps of configs/exp5.yaml are 16, 4, 4).
cd "$(dirname "$0")/.." || exit 1
source .venv/bin/activate

cell() {
  python scripts/pilot.py comprehension --model "$1" --budget "$2" --mode "$3" --multiplier "$4"
}
export -f cell

cells() {   # model baseline constrained
  for m in 0.8 1.2 2.4 3.2 4.8; do
    for budget in "$2" "$3"; do
      for mode in working direct; do
        echo "$1 $budget $mode $m"
      done
    done
  done
}

run_model() {   # model baseline constrained processes
  for pass in 1 2 3; do     # passes 2 and 3 only finish gates that an error interrupted
    echo "[$(date '+%F %T')] $1: pass $pass"
    cells "$1" "$2" "$3" | xargs -P "$4" -L 1 bash -c 'cell "$0" "$1" "$2" "$3"'
  done
  echo "[$(date '+%F %T')] $1: done"
}

echo "[$(date '+%F %T')] gate started at commit $(git rev-parse --short HEAD), tag exp5-frozen at $(git rev-list -n1 --abbrev-commit exp5-frozen)"
run_model anthropic/claude-haiku-4.5 8000 0 8 &
run_model openai/gpt-oss-20b high medium 4 &
run_model qwen/qwen3-14b none 0 4 &
wait
echo "[$(date '+%F %T')] gate finished"
