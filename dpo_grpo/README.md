# DPO и GRPO на Qwen3.5-0.8B для школьных задач по математике

**ФИО:** Царёв Михаил Сергеевич  
**Группа:** М05-607в

Задание: сравнить DPO и GRPO при одинаковом бюджете генераций на `Qwen/Qwen3.5-0.8B`
(один и тот же класс `AutoModelForCausalLM` при обучении и в `predict.py`), обучаются
только LoRA-адаптеры через `DPOTrainer` и `GRPOTrainer` из TRL 1.19

**Ссылка на итоговый DPO-адаптер:** [Whirav/qwen3.5-0.8b-dpo-math-r16](https://huggingface.co/Whirav/qwen3.5-0.8b-dpo-math-r16)  
**Ссылка на GRPO-адаптер:** [Whirav/qwen3.5-0.8b-grpo-math-r16](https://huggingface.co/Whirav/qwen3.5-0.8b-grpo-math-r16)  
Абляция DPO β=0,5: `adapters/dpo_ablation_beta05`

## Результаты

| Метод | Генераций | Генерация, мин | Обучение, мин | Всего, мин | Dev accuracy | Доля с «####» | Ср. длина, ток. | McNemar p vs base |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Базовая модель | 0 | 0,00 | 0,00 | 0,00 | 47,00% | 86,67% | 144,7 | — |
| DPO, этап 1 (β=0,1, 100 шагов) | 2000 | 23,02 | 1,69 | 24,71 | 53,00% | 96,33% | 111,3 | 0,0535 |
| DPO, итог (+30 шагов на 276 парах без формата) | 2000 | 23,02 | 2,81 | 25,83 | 51,67% | 97,67% | 99,1 | 0,1405 |
| GRPO (β=0,04, 250 шагов) | 2000 | 36,42 | 6,75 | 43,17 | 55,00% | 97,33% | 113,7 | 0,0043 |
| DPO-абляция (β=0,5, 100 шагов) | 2000 | 23,02 | 1,56 | 24,58 | 51,67% | 89,00% | 144,0 | — |

Подробности, таблица экспериментов и разбор ошибок — в [report.md](report.md),
сводка для проверки — в [experiments.csv](experiments.csv)

### Как замерено время

Для GRPO генерация выполняется внутри on-policy шагов обучения. Раздельные
`generation_minutes` и `train_minutes` замерены инструментированным `train_grpo.py`:
`TimedGRPOTrainer` оборачивает `_generate`

Из-за параллельного перезапуска доля генерации (~82–85%) применена к исходному
`total_minutes`. Для DPO сбор пар вынесен в `generation_minutes`, `train_minutes` —
время `DPOTrainer`, `total_minutes` — их сумма

Сбор пар для DPO (2000 решений на 500 задачах) занял 23,0 мин и дал 922 пары на
278 задачах. GRPO получил ровно столько же генераций: 250 шагов × 2 задачи ×
4 решения = 2000. График награды — в `reward_curve.png`

На тесте (1319 задач, без эталонов) доля ответов с «####» и числом:
базовая **83,17%**, DPO **95,45%**, GRPO **95,45%**

Файлы: `test_answers_base.jsonl`, `test_answers_dpo.jsonl`, `test_answers_grpo.jsonl`

### Дополнительные улучшения и абляции

| Эксперимент | Dev accuracy | Dev формат | Внутр. val (100) | Тест формат |
| --- | --- | --- | --- | --- |
| GRPO DAPO+/Dr.GRPO (mixed, group 8, length penalty, clip-higher) | 55,67% | 95,33% | 67,00% | 91,43% |
| GRPO DAPO+ + 30 шагов форматного DPO | 52,00% | 97,33% | 56,00% | 97,12% |
| GRPO только форматная награда | 50,33% | 92,67% | 55,00% | — |
| GRPO случайная награда (0/1) | 43,33% | 82,33% | 52,00% | — |
| DPO итеративный, 2 раунда on-policy (1000+1000) | 50,67% | 87,33% | 57,00% | — |
| DPO step-level (Step-DPO/SCDPO-подобные пары) | 26,33% | 90,67% | 31,00% | — |
| SimPO (reference-free, length-normalized) | 54,67% | 86,00% | 67,00% | — |
| DPO `sigmoid_norm` (length-normalized loss) | 46,00% | 70,67% | 52,00% | — |

Внутренний val — 100 задач из train-пула, не входивших в 500 обучающих
(доверительные интервалы и McNemar — в `results/stats_dev.json` и
`results/stats_internal_val.json`)

Финальными для сдачи остаются `adapters/dpo` и `adapters/grpo`: они проходят порог
доли формата на тесте ≥95% и дают лучшую dev-точность

Исследовательские адаптеры (`grpo_dapo*`, `grpo_dapo_fmt`, `dpo_iter*`, `dpo_step`,
`simpo`, `dpo_sigmoid_norm`, `grpo_format_only`, `grpo_random`, а также seed-2
варианты) лежат локально и не включены в коммит; они воспроизводятся командами
из раздела «Остальные варианты»

## Файлы

- `common.py` — промпт, загрузка модели/адаптера, генерация
- `predict.py` — ответы на тест (`--adapter none | путь | HF id`)
- `collect_dpo_pairs.py`, `filter_nofmt_pairs.py` — сбор пар DPO и отбор пар для этапа 2
- `filter_pairs.py`, `build_step_pairs.py` — length-balance фильтр пар и step-level пары
- `train_dpo.py`, `train_grpo.py`, `train_simpo.py` — обучение LoRA (DPO/GRPO/SimPO)
- `run_dev.py`, `score.py`, `analyze_errors.py`, `error_taxonomy.py` — оценка и анализ
- `stats_report.py`, `lenient_score.py`, `make_reward_curve.py`, `make_internal_val.py` — статистика и графики
- `experiments.csv`, `reward_curve.png`, `reward_history.csv`, `report.md`
- `test_answers_base.jsonl`, `test_answers_dpo.jsonl`, `test_answers_grpo.jsonl`
- `dpo_pairs.jsonl`, `dpo_pairs_nofmt.jsonl`, `dpo_generations.jsonl`, `results/`

## Установка

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Модель `Qwen/Qwen3.5-0.8B` скачивается с Hugging Face Hub автоматически; можно также
положить её в `models/Qwen3.5-0.8B` или задать `MODEL_PATH=/path/to/model`

Файлы `data/train.jsonl`, `data/dev.jsonl`, `data/test_inputs.jsonl` берутся из
материалов задания и в репозиторий не коммитятся

## Обучение итогового адаптера

Запускается на RTX 4070 8 ГБ и Colab T4 (`fp16`, без `bf16`)

### DPO

Сбор пар (2000 решений на 500 задачах), этап 1 на всех парах, этап 2 только на парах,
где `rejected` не содержит разбираемого «#### <число>»:

```bash
# сбор пар: 2000 решений -> dpo_generations.jsonl, 922 пары -> dpo_pairs.jsonl
python collect_dpo_pairs.py \
  --n-tasks 500 --k 4 --batch-tasks 4 --dtype float16
# метаданные сбора: results/dpo_collection.json

# этап 1: 100 шагов DPO на всех парах
python train_dpo.py --pairs dpo_pairs.jsonl --output adapters/dpo_stage1 \
  --max-steps 100 --batch-size 2 --grad-accum 2 \
  --lr 3e-5 --beta 0.1 --dtype float16

# отбор пар для этапа 2: -> dpo_pairs_nofmt.jsonl (276 пар)
python filter_nofmt_pairs.py

# этап 2: 30 шагов, старт от адаптера этапа 1
python train_dpo.py --pairs dpo_pairs_nofmt.jsonl \
  --init-adapter adapters/dpo_stage1 --output adapters/dpo \
  --max-steps 30 --batch-size 1 --grad-accum 4 \
  --lr 1e-5 --beta 0.1 --dtype float16
```

### GRPO

On-policy обучение 250 шагов с 4 генерациями на задачу, затем кривая награды:

```bash
# обучение: -> adapters/grpo
python train_grpo.py --output adapters/grpo \
  --max-steps 250 --num-generations 4 --per-device-batch 8 \
  --lr 1e-5 --beta 0.04 --dtype float16

# график награды: -> reward_curve.png, reward_history.csv
python make_reward_curve.py
```

## Остальные варианты

Абляция β в DPO (β=0,5 вместо 0,1, остальные настройки как на этапе 1):

```bash
python train_dpo.py --pairs dpo_pairs.jsonl --output adapters/dpo_ablation_beta05 \
  --max-steps 100 --batch-size 2 --grad-accum 2 \
  --lr 3e-5 --beta 0.5 --dtype float16
```

Улучшения и абляции:

```bash
# внутренний val: 100 задач из train-пула, вне 500 обучающих
python make_internal_val.py

# GRPO DAPO+/Dr.GRPO: 278 mixed-задач, group 8, 2000 генераций
python train_grpo.py --output adapters/grpo_dapo \
  --task-select mixed --num-generations 8 --per-device-batch 8 \
  --max-steps 250 --scale-rewards none --epsilon-high 0.28 \
  --mask-truncated-completions --length-penalty 0.0005 \
  --format-min-prefix 20 --format-require-digit \
  --dtype float16 --seed 42

# seed 2: тот же пул задач (--task-seed 42), другой seed сэмплирования/обучения
python train_grpo.py --output adapters/grpo_dapo_s2 \
  --task-select mixed --task-seed 42 --num-generations 8 --per-device-batch 8 \
  --max-steps 250 --scale-rewards none --epsilon-high 0.28 \
  --mask-truncated-completions --length-penalty 0.0005 \
  --format-min-prefix 20 --format-require-digit \
  --dtype float16 --seed 43

# контрольные награды: только формат
python train_grpo.py --output adapters/grpo_format_only \
  --task-select mixed --num-generations 8 --per-device-batch 8 \
  --max-steps 250 --scale-rewards none --epsilon-high 0.28 \
  --mask-truncated-completions --format-reward 0.1 \
  --format-min-prefix 20 --format-require-digit \
  --reward-type format_only --dtype float16

# контрольные награды: случайные 0-1 (без format bonus)
python train_grpo.py --output adapters/grpo_random \
  --task-select mixed --num-generations 8 --per-device-batch 8 \
  --max-steps 250 --scale-rewards none --epsilon-high 0.28 \
  --mask-truncated-completions --format-reward 0.0 \
  --reward-type random --dtype float16

# форматная доработка DAPO+ адаптера: 30 шагов DPO на dpo_pairs_nofmt
python train_dpo.py --pairs dpo_pairs_nofmt.jsonl \
  --init-adapter adapters/grpo_dapo --output adapters/grpo_dapo_fmt \
  --max-steps 30 --batch-size 1 --grad-accum 4 \
  --lr 1e-5 --beta 0.1 --dtype float16

# DPO итеративный: 2 раунда on-policy, по 250 задач x k=4 = 1000 генераций на раунд
# раунд 1: сбор пар, фильтр
python collect_dpo_pairs.py --n-tasks 250 --start 0 --k 4 --seed 42 \
  --dtype float16 --out-generations dpo_generations_iter1.jsonl \
  --out-pairs dpo_pairs_iter1.jsonl \
  --results results/dpo_iter1_collection.json
python filter_pairs.py --input dpo_pairs_iter1.jsonl \
  --output dpo_pairs_iter1_balanced.jsonl --max-len-ratio 0.5 --dedupe

# раунд 1: обучение -> adapters/dpo_iter1
python train_dpo.py --pairs dpo_pairs_iter1_balanced.jsonl \
  --output adapters/dpo_iter1 --max-steps 58 --batch-size 2 --grad-accum 2 \
  --lr 3e-5 --beta 0.1 --dtype float16 --no-grad-checkpointing

# раунд 2: генерации уже от адаптера раунда 1
python collect_dpo_pairs.py --n-tasks 250 --start 250 --k 4 --seed 42 \
  --adapter adapters/dpo_iter1 --dtype float16 \
  --out-generations dpo_generations_iter2.jsonl \
  --out-pairs dpo_pairs_iter2.jsonl \
  --results results/dpo_iter2_collection.json
python filter_pairs.py --input dpo_pairs_iter2.jsonl \
  --output dpo_pairs_iter2_balanced.jsonl --max-len-ratio 0.5 --dedupe

# раунд 2: обучение от адаптера раунда 1 -> adapters/dpo_iter
python train_dpo.py --pairs dpo_pairs_iter2_balanced.jsonl \
  --init-adapter adapters/dpo_iter1 --output adapters/dpo_iter \
  --max-steps 58 --batch-size 2 --grad-accum 2 \
  --lr 1e-5 --beta 0.1 --dtype float16

# альтернативные loss/пары: SimPO, length-normalized DPO, step-level DPO
python train_simpo.py --pairs dpo_pairs.jsonl --output adapters/simpo \
  --max-steps 100 --batch-pairs 1 --grad-accum 4 \
  --lr 2e-5 --beta 2.0 --gamma 1.0 --dtype float16

python train_dpo.py --pairs dpo_pairs.jsonl \
  --output adapters/dpo_sigmoid_norm --max-steps 100 \
  --batch-size 2 --grad-accum 2 --lr 3e-5 --beta 0.1 \
  --loss-type sigmoid_norm --dtype float16 --no-grad-checkpointing

# step-пары без новых генераций: -> dpo_pairs_step.jsonl (739 пар)
python build_step_pairs.py
python train_dpo.py --pairs dpo_pairs_step.jsonl \
  --output adapters/dpo_step --max-steps 100 \
  --batch-size 2 --grad-accum 2 --lr 3e-5 --beta 0.1 \
  --dtype float16 --no-grad-checkpointing
```

Замечания по воспроизведению:

- SimPO на этой 8-ГБ карте работает только с `--batch-pairs 1 --grad-accum 4`,
  иначе логits по словарю 248k токенов не помещаются в память
- при параллельной нагрузке на GPU используйте `--no-grad-checkpointing` только
  когда карта свободна
- `--task-seed` нужен, чтобы seed-2 использовал тот же 500-задачный пул и те же
  278 mixed-задач, но другой RNG сэмплирования/обучения

## Предсказание

Жадная генерация без сэмплирования, порядок примеров сохраняется, формат — строка на
пример. Промпт и параметры генерации одинаковы для всех моделей: `common.py: INSTRUCTION`,
`do_sample=False`, `max_new_tokens=256`

По умолчанию `predict.py` использует `float16` и `batch_size=16`; батч дополняется до
фиксированной формы 16×256 токенов, поэтому ответы не зависят от того, как нарезан
входной файл (проверено на случайном сабсете 100 задач: 100/100 совпадений). Для
воспроизведения файлов оставляйте `--batch-size 16`

```bash
# ответы базовой модели и итоговых адаптеров на test_inputs.jsonl
python predict.py --adapter none \
  --input data/test_inputs.jsonl --output test_answers_base.jsonl

python predict.py --adapter adapters/dpo \
  --input data/test_inputs.jsonl --output test_answers_dpo.jsonl

python predict.py --adapter adapters/grpo \
  --input data/test_inputs.jsonl --output test_answers_grpo.jsonl
```

Для замеров на dev с метрикой:

```bash
# базовая модель: predict + score
python predict.py --adapter none \
  --input data/dev.jsonl --output dev_answers_base.jsonl
python score.py --pred dev_answers_base.jsonl --ref data/dev.jsonl

# адаптеры: predict + метаданные замеров в results/
python run_dev.py --adapter none --output dev_answers_base.jsonl \
  --meta results/dev_base.json
python run_dev.py --adapter adapters/dpo --output dev_answers_dpo.jsonl \
  --meta results/dev_dpo.json
python run_dev.py --adapter adapters/grpo --output dev_answers_grpo.jsonl \
  --meta results/dev_grpo.json

# score со сравнением против базы
python score.py --pred dev_answers_grpo.jsonl --ref data/dev.jsonl \
  --base dev_answers_base.jsonl
```

Разбор ошибок и проверка на взлом награды:

```bash
python analyze_errors.py --answers dev_answers_grpo.jsonl --show-errors 5
python analyze_errors.py --answers test_answers_grpo.jsonl
```

Статистика strict/lenient, bootstrap CI, McNemar, таксономия ошибок:

```bash
python stats_report.py --ref data/dev.jsonl \
  --answers base=dev_answers_base.jsonl dpo=dev_answers_dpo.jsonl \
  grpo=dev_answers_grpo.jsonl grpo_dapo=dev_answers_grpo_dapo.jsonl

python error_taxonomy.py --answers dev_answers_grpo_dapo.jsonl \
  --ref data/dev.jsonl --examples 10
```
