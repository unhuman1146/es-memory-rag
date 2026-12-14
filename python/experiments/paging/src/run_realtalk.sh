#!/usr/bin/env bash
# Main run of protocols/2026-11-22-realtalk-confirmatory.md (run once). Pacing: >=2 s between request starts.
cd /d/moyuan-eval
export HF_HOME=/d/moyuan-eval/hf HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8 LLM_MIN_INTERVAL=2
echo "- $(date '+%Y-%m-%d %H:%M:%S')  MAIN RUN started: runs/realtalk, systems full,rag,ragchunk,rageq4k,v3-4k,v3-16k,v3-64k (sequential), 2 workers, LLM_MIN_INTERVAL=2, reader=judge hy4-flash-free; realtalk.py sha256 $(sha256sum src/realtalk.py | cut -c1-16), lme.py $(sha256sum src/lme.py | cut -c1-16), locomo.py $(sha256sum src/locomo.py | cut -c1-16)." >> protocols/LOG.md
./venv/Scripts/python -X utf8 src/realtalk.py --run realtalk --workers 2 > runs/realtalk.log 2> runs/realtalk.err; code=$?
echo "realtalk exit $code"; grep -E " n=" runs/realtalk.log
echo "- $(date '+%Y-%m-%d %H:%M:%S')  MAIN RUN finished (exit $code): $(grep -E ' n=' runs/realtalk.log | tr '\n' ';')" >> protocols/LOG.md
