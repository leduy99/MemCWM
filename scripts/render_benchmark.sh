#!/bin/bash
# Render every clip of a benchmark set with and without memory (the paper's protocol: seed 42, whole clips).
#   bash scripts/render_benchmark.sh DATA_DIR CLIP_LIST OUT_DIR [TASK NTASKS]
# DATA_DIR holds the clip folders; CLIP_LIST is bench/data/<set>_clips.txt. TASK/NTASKS split the clips over jobs
# (task k renders clips k, k+N, ...); finished takes are skipped. Needs MEMCWM_CHECKPOINT, LTX_CHECKPOINT, GEMMA_DIR.
set -eu
DATA=$1; LIST=$2; OUT=$3; K=${4:-0}; N=${5:-1}
mapfile -t CLIPS < <(grep -v '^\s*$' "$LIST")
for ((i = K; i < ${#CLIPS[@]}; i += N)); do
  c=${CLIPS[$i]}
  for mem in revisit none; do
    o=$OUT/$mem/$c
    [ -s "$o/take.mp4" ] && { echo "skip $mem/$c"; continue; }
    python -m memcwm.take --clip "$DATA/$c" --out "$o" --memory $mem --seed 42 --no-sbs
  done
done
