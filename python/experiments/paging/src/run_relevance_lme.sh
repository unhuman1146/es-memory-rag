#!/usr/bin/env bash
# After the exploratory LoCoMo runs free the GPU: embed LongMemEval turns once, then replicate the relevance check.
cd /d/moyuan-eval
export HF_HOME=/d/moyuan-eval/hf HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8
until [ -f runs/locomo-explore-analysis.txt ]; do sleep 60; done
[ -f runs/lme-turn-emb.npz ] || ./venv/Scripts/python -X utf8 src/relevance_eval.py --embed-lme 2>&1 | grep -v -i warn
./venv/Scripts/python -X utf8 - <<'EOF' 2>&1 | grep -v -i warn
import sys; sys.path.insert(0, 'src')
import relevance_eval as R
items = R.load_lme()
print('questions with a parsed time anchor:', sum(R.time_window(it['q'], it['qdate']) is not None for it in items))
C = dict(R.CONFIGS)
C.update({'cue0.1 + mmr0.3': dict(cue_w=.1, mmr=.3),
          'cue0.1 + mmr0.3 + time0.1': dict(cue_w=.1, mmr=.3, time_w=.1),
          'cue0.1 + mmr0.3 + time0.1 + bridge0.05': dict(cue_w=.1, mmr=.3, time_w=.1, bridge_w=.05),
          'all of the above + reconcile': dict(cue_w=.1, mmr=.3, time_w=.1, bridge_w=.05, cover=True)})
R.evaluate(items, budgets=(4000, 8000, 16000, 32000), configs=C)
EOF
