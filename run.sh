#!/bin/bash
# one command to try it: sets up python stuff the first time, then lets you type texts
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
  .venv/bin/pip -q install --upgrade pip
  .venv/bin/pip -q install scikit-learn pandas numpy openpyxl
fi
[ -f data/real_train.tsv ] || .venv/bin/python get_data.py
[ -f model.pkl ] || .venv/bin/python train.py
.venv/bin/python predict.py "$@"
