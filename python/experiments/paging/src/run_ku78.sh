#!/bin/bash
# 78 knowledge-update questions: 2.4.8-dev moyuan + RAG, then the unmodified 2.4.7 moyuan for comparison
set -e
cd /d/moyuan-eval; export HF_HOME=/d/moyuan-eval/hf PYTHONIOENCODING=utf-8
P=venv/Lib/site-packages/moyuan/adapters/chat_path.py
cp src/chat_path.2.4.8-dev.py $P
./venv/Scripts/python -X utf8 src/lme.py --systems moyuan,rag --types knowledge-update --run ku78-v248dev
cp src/chat_path.2.4.7.orig.py $P
./venv/Scripts/python -X utf8 src/lme.py --systems moyuan --types knowledge-update --run ku78-v247
cp src/chat_path.2.4.8-dev.py $P
echo ALL-DONE
