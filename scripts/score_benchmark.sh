#!/bin/bash
# Score the takes of render_benchmark.sh on a benchmark set (CPU is enough; --device cuda is faster).
#   bash scripts/score_benchmark.sh SET DATA_DIR OUT_DIR        SET = carla_revisit | loop | unreal
# Writes OUT_DIR/{models.json, revisit.json, fidelity.json}; tables are printed (and in the .md files).
set -eu
SET=$1; DATA=$2; OUT=$3
B=$(cd "$(dirname "$0")/../bench" && pwd)
cat > "$OUT/models.json" <<JSON
{"MemCWM": {"video": "$OUT/revisit/{clip}/take.mp4", "fps": 24},
 "MemCWM, no memory": {"video": "$OUT/none/{clip}/take.mp4", "fps": 24}}
JSON
python "$B/revisit_eval.py" --dataset "$DATA" --pairs "$B/data/${SET}_pairs.json" --models "$OUT/models.json" \
  --out "$OUT/revisit.json"
python "$B/fidelity_eval.py" --dataset "$DATA" --models "$OUT/models.json" --clips $(cat "$B/data/${SET}_clips.txt") \
  --bin 10 --out "$OUT/fidelity.json"
if [ "$SET" = loop ]; then
  python "$B/absence_split.py" "$OUT/revisit.json" "$B/data/loop_pairs.json" --bins 30,60,90 --out "$OUT/absence_split.json"
fi
