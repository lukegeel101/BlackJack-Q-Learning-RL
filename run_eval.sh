#!/usr/bin/env bash
# Multi-seed comparison of all four agents on shared shoes.
# Thin wrapper around compare_integrated.py; override with env vars:
#   HANDS=200000 SEEDS="1 2 3 4" WORKERS=4 ./run_eval.sh

set -euo pipefail

HANDS="${HANDS:-100000}"
SEEDS="${SEEDS:-1 2 3 4 5 6 7 8}"
WORKERS="${WORKERS:-4}"

# shellcheck disable=SC2086
python compare_integrated.py --hands "$HANDS" --seeds $SEEDS --workers "$WORKERS"
