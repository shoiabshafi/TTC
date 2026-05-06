#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=3

conda run --no-capture-output -n med-r1 \
    python /home/p24cs0004/TTC_new_codex/medical_ttc_chexagent_rad.py "$@"
