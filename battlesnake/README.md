# Battlesnake: бот для Duels

> **In English, briefly.** A Rust bot for arena.battlesnake.com that plays
> Standard Duels (11×11, two snakes) with a joint alpha-beta search over
> simultaneous move pairs, an Apex-style voronoi leaf evaluation, and a hard
> per-move budget well under the 500 ms single-core limit. Every other arena
> mode is served by a one-ply adapter so the bot never answers `422`. Build with
> `cargo build --release --locked`, verify with `sh tools/check.sh` and
> `python3 tools/bench_move.py`, package with `sh tools/package_release.sh`,
> deploy with `tools/setup-server.sh`. Details below (Russian), and in
> [`docs/model.md`](docs/model.md), [`docs/hypotheses.md`](docs/hypotheses.md),
> [`docs/arena.md`](docs/arena.md), [`docs/deploy.md`](docs/deploy.md).

Бот для [arena.battlesnake.com](https://arena.battlesnake.com) на Rust. Играет
Standard Duels (11×11, две змеи) поиском по совместному дереву ходов; остальные
режимы арены (Standard на 3–4 змеи, Royale, Constrictor) обслуживает отдельный
адаптер, чтобы не отвечать отказом и не отдавать игру.

Жёсткое требование задания — **ответ строго меньше 500 мс на одном ядре**.
Проектный ориентир: p99 ≤ 200 мс на локальном HTTP `/move` в release, ни одного
ответа ≥ 500 мс. Оба числа измеряются здесь же, `tools/bench_move.py`.

Код — это состояние коммита `a4ce4ac` из рабочего репозитория проекта: то, что
выложено на боевой хост (`SNAKE_POLICY=joint-apex-late`, бюджет 180 мс по
умолчанию, 400 мс на хосте). Из поставки убраны эксперименты, которые не дошли
до бота: артефакты прогонов, реплеи арены, ветки-полки `attic/*` и часть
инструментов, которым нужны эти артефакты.

## Что внутри

```
src/                  бот: HTTP, маршрутизация режимов, дуэльный поиск, оценка
  main.rs             axum-сервер, таймауты, отказы, диагностический заголовок
  strategy.rs         доска, проекция хода, корневой guard, выбор политики
  strategy/search.rs  совместный alpha-beta: узлы, бюджет, killer-ходы, окно
  strategy/apex.rs    листовая оценка (voronoi по времени освобождения тела)
  strategy/space.rs   позиционные термы и кэш пространства
  strategy/royale.rs  адаптер для Standard-4, Royale и Constrictor (`multi-v1`)
tests/fixtures/       позиции для тестов и бенчмарка
config/               реестр плеч для панели (`strong-dev.json`) и объявленные панели
tools/                сборка, гейт, замер задержки, пакет релиза, выкладка
docs/                 модель, гипотезы, арена, выкладка
```

## Требования

- Rust **1.99.0** с `rustfmt` и `clippy` (версия закреплена в
  [`rust-toolchain.toml`](rust-toolchain.toml); системный rustc без rustup версию
  из TOML не переключит — проверь `rustc --version`).
- Linux: `taskset` для одноядерных замеров, Python 3 для инструментов.
- Для полного smoke-дуэля — Go и `sh tools/bootstrap-cli.sh` (собирает
  официальный Rules CLI v1.2.3 в `.local/`, репозиторий не меняет). Без него
  проверка HTTP-контракта всё равно идёт, а CLI-дуэль пропускается с сообщением.
- Для `tools/setup-server.sh` — Arch Linux с systemd и Caddy (скрипт сам ставит
  Caddy и пишет unit).

## Сборка и запуск

```sh
cargo build --release --locked
./target/release/snake-duels                  # 127.0.0.1:8080, политика joint-apex-late
```

Проверка, что процесс жив и отвечает как арена:

```sh
curl -s http://127.0.0.1:8080/                # {"apiversion":"1",...,"version":"0.1.0-joint-apex-late"}
```

`GET /` отдаёт `SNAKE_VERSION` (если задан), а не версию из `Cargo.toml`: на
хосте метку ставит unit, поэтому выкладку можно проверить вопросом боту.

Минимальный `/move` (11×11, две змеи, наш ход вправо по свободной строке):

```sh
curl -s -X POST -H 'Content-Type: application/json' \
  -d '{"turn":12,
       "game":{"id":"manual","ruleset":{"name":"standard","version":"1.2.3",
               "settings":{"hazardDamagePerTurn":14}},"map":"standard","timeout":500},
       "board":{"width":11,"height":11,
                "snakes":[{"id":"you","name":"you","health":90,
                           "body":[{"x":0,"y":0},{"x":0,"y":1},{"x":0,"y":2}]},
                          {"id":"rival","name":"rival","health":90,
                           "body":[{"x":6,"y":6},{"x":6,"y":5},{"x":6,"y":4}]}],
                "food":[{"x":1,"y":0}],"hazards":[]},
       "you":{"id":"you","health":90,
              "body":[{"x":0,"y":0},{"x":0,"y":1},{"x":0,"y":2}]}}' \
  http://127.0.0.1:8080/move                   # {"move":"right"} — единственный законный ход
```

`/start` и `/end` не парсятся и отвечают `{}`: отказ на них стоил бы игры, а
содержимое на ход не влияет.

## Переменные окружения

| Переменная | По умолчанию | Что делает |
|---|---|---|
| `SNAKE_BIND` | `127.0.0.1:8080` | адрес прослушивания; `0` в порту — свободный порт (так делают smoke и бенч) |
| `SNAKE_POLICY` | `joint-apex-late` | плечо поиска; полный список — таблица dispatch в `src/main.rs`, её сверяет `python3 tools/check_arms.py` |
| `SNAKE_VERSION` | версия крейта | метка в `GET /`; на хосте — `0.2.0` из манифеста |
| `SNAKE_BUDGET_MS` | — (у политики своё число: 180) | потолок поиска, мс; для замера «что даёт другой потолок», не для продакшена без панели |
| `SNAKE_NODES` | — | узел-кап вместо часов: только так два бинарника сравнимы по решениям |
| `SNAKE_WEIGHTS` | веса Apex | точечная замена весов оценки, `area=6,hunt=0` |
| `SNAKE_WORKERS` | `8` | воркеры рантайма; на одном ядре лучше `2` (замер в `docs/deploy.md`) |
| `SNAKE_SEARCH_STATS` | выкл. | добавляет заголовок `x-snake-search: глубина,узлы,мкс,причина` |
| `SNAKE_CONSTRICTOR_SIDE` | выкл. | экспериментальная комната Constrictor (`1` включает) |

## Проверки

Полный локальный гейт: форматирование, clippy, unit-тесты, release-сборка,
реестр плеч, HTTP-контракт.

```sh
sh tools/check.sh          # то же, но печатает только падения, лог в artifacts/
python3 tools/smoke_bot.py # только контракт (быстро)
cargo test --locked        # 51 тест
```

Замер задержки на одном ядре — то, из-за чего задание вообще не принимают:

```sh
python3 tools/bench_move.py --bot-cpu 2 --driver-cpu 0 \
  --policy joint-apex-late --diagnostics --output artifacts/bench.json
```

Бот прибит `taskset` к `--bot-cpu`, драйвер — к другому **физическому** ядру
(скрипт проверяет, что это разные ядра). Отчёт: p50/p95/p99/max по когортам
(холодный процесс и keep-alive), счётчики `timeout`, `invalid`, `transport`,
`at_or_over_500ms`, гистограмма глубины и причин остановки. Любое ненулевое
значение счётчика — провал, а не «шум».

Три одновременные заявки на одно ядро (арена присылает несколько игр сразу):

```sh
SNAKE_BIND=127.0.0.1:8098 taskset -c 2 ./target/release/snake-duels &
python3 tools/concurrency_probe.py --port 8098 --concurrency 1,3,5 --driver-cpu 0
```

Замер этой поставки (Ryzen 9 7845HX, бот на CPU 2, драйвер на CPU 0, политика
`joint-apex-late`, 4120 запросов в 8 когортах, [`docs/measurements/bench-latency-7845hx.json`](docs/measurements/bench-latency-7845hx.json)):

| когорта | p50 | p99 | max | ≥ 500 мс | глубина |
|---|---|---|---|---|---|
| `typical_11x11`, холодный процесс | 180,4 | 181,6 | 181,6 | 0 | 11 |
| `typical_11x11`, keep-alive | 180,3 | 180,6 | 181,5 | 0 | 11 |
| `contested_11x11`, холодный | 180,3 | 180,3 | 180,3 | 0 | 11 |
| `contested_11x11`, keep-alive | 180,3 | 180,4 | 180,9 | 0 | 11 |
| `stress_64x64`, keep-alive | 180,5 | 180,8 | 181,5 | 0 | 10 |
| `fallback_1ms` (таймаут 1 мс) | 0,06 | 0,45 | 1,7 | 0 | 0 (`short-timeout`) |

Таймаутов, невалидных ответов и транспортных ошибок — 0 во всех когортах.
Одновременных заявок: 1 → 182 мс, 3 → 183 мс, 5 → 185 мс худший ответ
(`tools/concurrency_probe.py`). Бинарь этой сборки побитово совпал с выложенным
(`sha256 19c379ff…`), то есть числа относятся к тому коду, что играет на арене.

## Пакет релиза

```sh
sh tools/package_release.sh                                   # гейт, сборка, пакет в dist/
sh tools/package_release.sh --bench                           # плюс замер этого бинаря
python3 tools/manifest.py check dist/snake-duels-<ver>-<sha7> --strict
```

Пакет — `dist/snake-duels-<version>-<sha7>/`: бинарь, `SHA256SUMS` и
`manifest.json`. Манифест пишет только `tools/manifest.py`: метка `release`
(`0.2.0+build.113.a4ce4ac`), хеш дерева исходников, sha256 и размер бинаря, и
запись на каждый замер с полем `measured_on`. Число от другого бинаря остаётся
видимым как «измерено не на этой сборке» (`kind: none`, `claim: null`), а не
переезжает в новый пакет. Скрипт отказывается паковать грязное дерево
(`git status` не пуст) и падает, если `HEAD` уехал во время сборки. Он ожидает,
что каталог бота — корень своего git-репозитория: если каталог лежит внутри
чужого репозитория, в манифест попадёт коммит и хеш дерева объемлющего
репозитория. Для самостоятельной поставки сделай `git init` в каталоге бота и
первый коммит.

## Выкладка

Скрипт ставит бота обычным пользователем (бот живёт в `~/snake` под ним же),
пишет systemd-unit с `CPUAffinity`, ставит Caddy, сверяет sha256 с манифестом и в
конце сам присылает те же `GET /` и `POST /move`, что и арена, падая, если хоть
один проксированный ответ дошёл до 0,5 с:

```sh
bash tools/setup-server.sh --dist ~/snake-duels-0.2.0-<sha7> --domain snake.example.org
bash tools/setup-server.sh --check-only
bash tools/setup-server.sh --rollback prev
```

Подробности, каверзы (SIGILL от AVX-512 в std системного rustc, IPv6-only хост,
число воркеров) и проверка после выкладки — [docs/deploy.md](docs/deploy.md).

## Документы

- [docs/model.md](docs/model.md) — как принимается ход: маршрутизация, бюджет,
  поиск, оценка, терминалы, диагностика.
- [docs/hypotheses.md](docs/hypotheses.md) — что проверено: принято, отклонено,
  заблокировано, с числами и условиями переоткрытия. Отклонённые идеи — там же,
  чтобы за них не платили второй раз.
- [docs/arena.md](docs/arena.md) — что показывают опубликованные игры: счёт по
  режимам, анатомия дуэльных поражений, задержка по архиву.
- [docs/deploy.md](docs/deploy.md) — выкладка, откат, проверка на хосте.
- [docs/learning/ideas/](docs/learning/ideas/) — сами карточки гипотез.

## Что проверено, а что нет

- Локально: 51 тест, гейт, HTTP-контракт, пакет с манифестом, одноядерный замер
  задержки (числа — в [docs/arena.md](docs/arena.md#задержка)).
- Арена: доля побед по режимам из архива опубликованных игр. Это не место в
  лидерборде: место определяется только лидербордом Duels и ничем из этой
  поставки не подтверждается.
- Эталоны курса (Novice, Apprentice, Journeyman, Expert) недоступны: их
  репозитория и протокола в открытом виде нет, локальные суррогаты — не эталоны.
  Поэтому зачёт курса остаётся `BLOCKED / NOT RUN`.
- В поставку не входят архивы реплеев (`artifacts/`), поэтому инструменты,
  которым нужен архив (сравнение решений на позициях арены, аудит легальности),
  здесь отсутствуют; их роль и результаты описаны в карточках.
