#!/usr/bin/env bash
# Waits for the confirmatory LoCoMo run to finish, runs its pre-registered analysis first,
# then the two exploratory systems (protocols/2026-11-21-locomo-equal-budget-rag.md, 2026-11-21-locomo-chunked-rag.md).
cd /d/moyuan-eval
export LLM_PROVIDER=opencode HF_HOME=/d/moyuan-eval/hf HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8
until grep -qE '^full +n=' runs/locomo.log; do sleep 60; done
./venv/Scripts/python -X utf8 src/analyze_locomo.py runs/locomo > runs/locomo/analysis.txt 2>&1
echo "- $(date '+%Y-%m-%d %H:%M:%S')  LoCoMo main run finished; confirmatory analysis written to runs/locomo/analysis.txt. Exploratory runs started: runs/locomo-rageq (rageq) and runs/locomo-ragchunk (ragchunk), src/locomo.py sha256 $(sha256sum src/locomo.py | cut -d' ' -f1)." >> protocols/LOG.md
./venv/Scripts/python -X utf8 src/locomo.py --systems rageq --run locomo-rageq --workers 2 > runs/locomo-rageq.log 2>&1 &
A=$!
./venv/Scripts/python -X utf8 src/locomo.py --systems ragchunk --run locomo-ragchunk --workers 2 > runs/locomo-ragchunk.log 2>&1 &
B=$!
wait $A; echo "rageq exit $?"; wait $B; echo "ragchunk exit $?"
./venv/Scripts/python -X utf8 src/analyze_locomo_eq.py > runs/locomo-explore-analysis.txt 2>&1
echo "- $(date '+%Y-%m-%d %H:%M:%S')  Exploratory runs finished; analysis written to runs/locomo-explore-analysis.txt." >> protocols/LOG.md
tail -3 runs/locomo-rageq.log runs/locomo-ragchunk.log
