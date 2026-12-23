# LoRA для вызовов инструментов на Qwen3.5-0.8B

**ФИО:** Царёв Михаил Сергеевич  
**Группа:** М05-607в

Задание: дообучить `Qwen/Qwen3.5-0.8B` адаптером LoRA так, чтобы по запросу и списку
инструментов модель возвращала JSON-список вызовов `[{"name": ..., "arguments": {...}}]`
(или `[]`, если подходящего инструмента нет)

**Ссылка на итоговый адаптер:** [Whirav/qwen3.5-0.8b-lora-tools-r16-all-2ep-negfix](https://huggingface.co/Whirav/qwen3.5-0.8b-lora-tools-r16-all-2ep-negfix)
Предыдущий вариант: [Whirav/qwen3.5-0.8b-lora-tools-r16-all](https://huggingface.co/Whirav/qwen3.5-0.8b-lora-tools-r16-all)

## Результаты

| Модель | Dev accuracy | С инструментом | Без инструмента |
| --- | --- | --- | --- |
| Базовая, zero-shot | 25,67% | 30,83% | 5,00% |
| Базовая, 3-shot | 42,33% | 48,75% | 16,67% |
| LoRA r=16, все линейные, 1 эпоха | 82,00% | 78,75% | **95,00%** |
| **LoRA r=16, все линейные, 2 эпохи + negfix (итог)** | **83,00%** | **80,00%** | **95,00%** |
| QLoRA r=16, все линейные, 4bit | 81,00% | 78,33% | 91,67% |
| LoRA r=16, только attention | 80,67% | 77,50% | 93,33% |
| LoRA r=8, все линейные | 80,00% | 77,08% | 91,67% |

Подробности, таблица экспериментов и разбор ошибок — в [report.md](report.md),
сводка для проверки — в [experiments.csv](experiments.csv).

## Файлы

- `train.py` — обучение LoRA / QLoRA / DoRA
- `predict.py` — генерация ответов с выбором модели
- `fc_common.py` — промпт, парсинг JSON-ответа, жадная генерация
- `score.py` — метрика задания (`--pred`, `--ref`, `--errors`)
- `test_answers_base.jsonl` — ответы базовой модели (zero-shot) на `data/test_inputs.jsonl`
- `test_answers.jsonl` — ответы итогового адаптера на `data/test_inputs.jsonl`
- `experiments.csv` — таблица с данными запусков в сыром формате
- `adapters/lora_r16_all_2ep_negfix` — итоговый адаптер
- `adapters/lora_r16_all` — вариант 1 эпохи
- `results/` — логи обучения и метрики оценки вариантов
- `data/` — материалы задания (в репозиторий их нет, задание их не требовало)

## Установка

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# torch берётся из окружения Colab T4. Локально запускалось с torch==2.11.0+cu128.
```

## Обучение итогового адаптера

Запускается на RTX 4070 8 ГБ и Colab T4 (fp16, без bf16; пик используемой памяти ~2,6 ГБ):

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train.py \
  --out adapters/lora_r16_all_2ep_negfix --rank 16 --alpha 32 --target all \
  --epochs 2 --neg-exact --neg-nonempty --neg-ratio 0.2 \
  --batch-size 2 --grad-accum 8 --lr 2e-4 --log-every 25
```

Скрипт добавляет к `data/train.jsonl` синтетические негативы (20% ≈ 1250 из 6250 запросов с удалёнными нужными инструментами и ответом `[]`) причём в списке остаётся хотя
бы один инструмент  

Итоговый прогон: 6250 примеров, 782 шага (2 эпохи), 10 223 616 обучаемых
параметров, 34,4 мин, пик 2,64 ГБ (запуская прогон 3 и 4 дз одновременно, поэтому GPU делилась ресурсами с другим процессом. На незанятой видеокарте чистые
2×390 шагов по скорости первого замера ≈ 24 мин).

Остальные варианты в равных условиях (1 эпоха, старые негативы 25%):

```bash
python train.py --out adapters/lora_r16_all  --rank 16 --alpha 32 --target all  --batch-size 2 --grad-accum 8 --lr 2e-4
python train.py --out adapters/lora_r16_attn --rank 16 --alpha 32 --target attn --batch-size 2 --grad-accum 8 --lr 2e-4
python train.py --out adapters/lora_r8_all  --rank 8  --alpha 16 --target all  --batch-size 2 --grad-accum 8 --lr 2e-4
python train.py --out adapters/qlora_r16_all --rank 16 --alpha 32 --target all --quant 4bit --batch-size 2 --grad-accum 8 --lr 2e-4
```

## Предсказание

Жадная генерация без сэмплирования, порядок примеров сохраняется, формат — строка на пример:

```bash
python predict.py --adapter adapters/lora_r16_all_2ep_negfix \
  --input data/test_inputs.jsonl --output test_answers.jsonl

python predict.py --adapter none \
  --input data/test_inputs.jsonl --output test_answers_base.jsonl
```

Для замеров на dev с метрикой:

```bash
python predict.py --adapter adapters/lora_r16_all_2ep_negfix --input data/dev.jsonl --output dev_answers.jsonl
python score.py --pred dev_answers.jsonl --ref data/dev.jsonl --errors errors.jsonl
```

Базовые замеры из отчёта воспроизводятся через predict.py --adapter none: zero-shot без флага, 3-shot с --fewshot:

```bash
python predict.py --adapter none --input data/dev.jsonl --output dev_base_zeroshot.jsonl --batch-size 16
python score.py --pred dev_base_zeroshot.jsonl --ref data/dev.jsonl

python predict.py --adapter none --input data/dev.jsonl --output dev_base_3shot.jsonl --batch-size 16 --fewshot
python score.py --pred dev_base_3shot.jsonl --ref data/dev.jsonl
```
