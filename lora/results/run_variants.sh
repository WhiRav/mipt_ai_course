#!/bin/bash
set -e
cd /home/whirav/Projects/mipt/AI/LoRA
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python
$PY train.py --out adapters/lora_r8_all --rank 8 --alpha 16 --target all --epochs 1 --batch-size 2 --grad-accum 8 --lr 2e-4 --log-every 25 > logs_train_lora_r8_all.txt 2>&1
$PY train.py --out adapters/lora_r16_attn --rank 16 --alpha 32 --target attn --epochs 1 --batch-size 2 --grad-accum 8 --lr 2e-4 --log-every 25 > logs_train_lora_r16_attn.txt 2>&1
$PY train.py --out adapters/qlora_r16_all --rank 16 --alpha 32 --target all --quant 4bit --epochs 1 --batch-size 2 --grad-accum 8 --lr 2e-4 --log-every 25 > logs_train_qlora_r16_all.txt 2>&1
$PY train.py --out adapters/dora_r16_all --rank 16 --alpha 32 --target all --dora --epochs 1 --batch-size 2 --grad-accum 8 --lr 2e-4 --log-every 25 > logs_train_dora_r16_all.txt 2>&1
echo ALL_DONE
