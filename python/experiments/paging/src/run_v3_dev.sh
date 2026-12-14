#!/usr/bin/env bash
# Development runs of the v3 prototype (no claims; LoCoMo and LongMemEval are development data now).
# Low-rate mode: one request at a time, at least LLM_MIN_INTERVAL seconds apart, backoff on 429 (see lme.chat).
cd /d/moyuan-eval
export LLM_PROVIDER=opencode HF_HOME=/d/moyuan-eval/hf HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8 V3_BUDGET=4000 V3_MEM=1000 LLM_MIN_INTERVAL=2
echo "- $(date '+%Y-%m-%d %H:%M:%S')  DEV RUNS resumed in low-rate mode (1 worker, one process at a time, >=2 s between request starts, exponential backoff honouring Retry-After; transport change in lme.chat only, sha256 $(sha256sum src/lme.py | cut -c1-16)). Same v3 code and settings." >> protocols/LOG.md
./venv/Scripts/python -X utf8 src/paging_cmp.py --systems v3 --run v3-lme-4k --workers 1 > runs/v3-lme-4k.log 2>&1;    echo "lme v3 exit $?"
./venv/Scripts/python -X utf8 src/locomo.py --systems v3 --run v3-locomo-4k --workers 1 > runs/v3-locomo-4k.log 2>&1;  echo "locomo v3 exit $?"
./venv/Scripts/python -X utf8 src/locomo.py --systems v3m --run v3-locomo-4k --workers 1 >> runs/v3-locomo-4k.log 2>&1; echo "locomo v3m exit $?"
./venv/Scripts/python -X utf8 src/paging_cmp.py --systems v3m --run v3-lme-4k --workers 1 >> runs/v3-lme-4k.log 2>&1;  echo "lme v3m exit $?"
grep -hE " n=" runs/v3-lme-4k.log runs/v3-locomo-4k.log
echo "- $(date '+%Y-%m-%d %H:%M:%S')  DEV RUNS finished: $(grep -hE ' n=' runs/v3-lme-4k.log runs/v3-locomo-4k.log | tr '\n' ';')" >> protocols/LOG.md
