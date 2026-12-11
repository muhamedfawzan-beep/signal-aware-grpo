#!/bin/zsh
# Runs every arm with 3 seeds, 5 jobs at a time (about 30 minutes on a 10-core laptop).
cd "$(dirname "$0")/.."
mkdir -p results/logs
for seed in 0 1 2; do for arm in all random signal adaptive; do echo "$arm $seed"; done; done |
  xargs -P 5 -L 1 zsh -c 'PYTHONPATH=. .venv/bin/python scripts/train.py --arm $0 --seed $1 --steps 400 --threads 2 > results/logs/$0_s$1.log 2>&1'
