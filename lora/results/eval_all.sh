#!/bin/bash
# Оценка всех вариантов на dev и сборка experiments.csv
set -e
cd /home/whirav/Projects/mipt/AI/LoRA
PY=.venv/bin/python
for name in lora_r16_all lora_r8_all lora_r16_attn qlora_r16_all dora_r16_all; do
  if [ ! -d "adapters/$name" ]; then echo "skip $name"; continue; fi
  $PY predict.py --adapter "adapters/$name" --input data/dev.jsonl --output "dev_pred_${name}.jsonl" --batch-size 16 > "predict_dev_${name}.log" 2>&1
  $PY score.py --pred "dev_pred_${name}.jsonl" --ref data/dev.jsonl --errors "dev_errors_${name}.jsonl" > "score_${name}.txt"
  echo "done $name"
done
