# Выкладка и откат

Цель: бот отвечает по HTTPS, прибит к одному ядру, живёт под обычным
пользователем, а каждая выкладка проверяема вопросом боту и откатывается одной
командой.

## 1. Что нужно заранее

- Хост с Linux и systemd (скрипт рассчитан на Arch Linux: он ставит `caddy`
  пакетным менеджером).
- DNS-запись домена на этот хост. IPv4 не обязателен: проверенный хост был
  IPv6-only (`AAAA`), и арена доставала бота по IPv6 — для неё это не блокер.
- Открытые 80/443 для выпуска сертификата. Файрвол и DNS скрипт не трогает.
- Пользователь с `sudo`, **не root**: бот работает под тем же пользователем, что
  запускает скрипт, и прав root у него нет.

## 2. Пакет

```sh
sh tools/package_release.sh --bench
python3 tools/manifest.py check dist/snake-duels-<version>-<sha7> --strict
```

`package_release.sh` сначала гоняет гейт (`tools/check.sh`), потом собирает
release, затем пишет пакет: бинарь, `SHA256SUMS`, `manifest.json`. Манифест
содержит метку `release` (`0.2.0+build.113.a4ce4ac`), хеш дерева исходников,
sha256 и размер бинаря, политику и каждый замер с полем `measured_on`. Скрипт
отказывается паковать грязное дерево и падает, если `HEAD` уехал во время
сборки: иначе бинарь и манифест описывают разные исходники.

Перенеси каталог пакета на хост любым способом (scp, rsync, флешка) — скрипт
выкладки принимает и каталог, и файл бинаря.

## 3. Сборка под другой процессор: почему это отдельный шаг

Пакет, собранный с `target-cpu=native` на машине разработчика, на сервере может
не запуститься. Проверенный случай: сборочная машина — Zen 4, хост — EPYC-Rome
(Zen 2), и любой бинарник падал с `SIGILL` ещё до `main`, включая hello world,
потому что предкомпилированный `libstd` системного rustc был собран с AVX-512.
`RUSTFLAGS=-C target-cpu=generic` не помогал: rlib std уже готов.

Лечение — официальный toolchain вместо системного:

```sh
curl -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path \
     --profile minimal --default-toolchain 1.99.0 --component rustfmt,clippy
export PATH=$HOME/.cargo/bin:$PATH          # только в этой сессии
~/.cargo/bin/rustc -vV                      # 1.99.0, без пометки сборщика дистрибутива

CARGO_TARGET_DIR=target/host RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release
objdump -d target/host/release/snake-duels | grep -c -E '%zmm|%k[0-7]'   # должно быть 0
```

`x86-64-v3` (AVX2/BMI2/FMA) — потолок Zen 2. Отдельный `CARGO_TARGET_DIR`
нужен, чтобы не смешивать портативную сборку с нативной.

Полезно помнить: `x86-64-v3` — всё ещё не «любой x86-64». Если не знаешь, на
чём будет играть бот, собирай с `--target-cpu x86-64` и проверяй на хосте
замером, а не надеждой.

## 4. Автоматическая выкладка

```sh
bash tools/setup-server.sh --dist ~/snake-duels-0.2.0-<sha7> --domain snake.example.org
```

Что делает скрипт (`tools/setup-server.sh`):

1. сверяет sha256 бинаря с `manifest.json` — недокопированная копия
   отклоняется, а не выкладывается;
2. ставит бинарь в `~/snake/`, держит симлинк `current` и копию `prev` для
   откатa;
3. пишет `/etc/systemd/system/snake.service` с `User=<вы>`, `CPUAffinity`,
   `MemoryMax`, `ProtectSystem=strict`, `StateDirectory=snake` (в него хост
   складывает `reject-*.json`) и берёт `SNAKE_POLICY`/`SNAKE_VERSION` из
   манифеста;
4. ставит и настраивает Caddy как обратный прокси с TLS;
5. в конце присылает те же `GET /` и `POST /move`, что и арена, через публичный
   прокси и **падает**, если ответ не легальный ход, если сервис не прибит к
   одному ядру или если хоть один проксированный ответ дошёл до 500 мс.

Скрипт идемпотентен: повторный запуск с новым `--dist` выкладывает его, двигает
`current` и перезапускает сервис. Другие режимы:

```sh
bash tools/setup-server.sh --check-only                 # проверить, ничего не меняя
bash tools/setup-server.sh --rollback prev              # вернуть предыдущий релиз
bash tools/setup-server.sh --rollback <sha-prefix>      # вернуть конкретный
bash tools/setup-server.sh --list                       # что установлено
```

## 5. Ручной путь: unit и Caddyfile

Если скрипт не подходит (другой дистрибутив, другой прокси), минимум такой:

```ini
[Unit]
Description=Battlesnake Duels bot
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=snake
Group=snake
WorkingDirectory=/opt/snake
Environment=SNAKE_POLICY=joint-apex-late
Environment=SNAKE_VERSION=0.2.0
Environment=SNAKE_BUDGET_MS=400
Environment=SNAKE_WORKERS=2
ExecStart=/opt/snake/snake-duels
Restart=always
RestartSec=1
CPUAffinity=1
MemoryMax=1500M
NoNewPrivileges=yes
ProtectSystem=strict
ProtectHome=yes
PrivateTmp=yes
StateDirectory=snake

[Install]
WantedBy=multi-user.target
```

```
{
	admin off
	servers {
		protocols h1 h2
	}
}

snake.example.org {
	log {
		output stdout
		format json
	}
	reverse_proxy 127.0.0.1:8080 {
		transport http {
			keepalive 30s
			response_header_timeout 2s
			dial_timeout 1s
		}
	}
}
```

Прокси и бот разведены по ядрам (`CPUAffinity` у бота `1`, у Caddy — дроп-ин с
`CPUAffinity=0`): прокси стоит 0,09 мс p50, но забирать у поиска ядро ему незачем.

## 6. Число воркеров и бюджет

- `SNAKE_WORKERS=2` на одном ядре. Замер на боевом бинаре, одна заявка, 180 мс:
  8 воркеров — 369 тыс. узлов, 4 — 369 тыс., **2 — 420 тыс.**, 1 — 428 тыс.
  Лишние воркеры только отбирают время у поиска, а очередь снимает уже
  `spawn_blocking`.
- `SNAKE_BUDGET_MS=400` на хосте при лимите арены 500 мс. Это не «чем больше, тем
  лучше»: план получает `timeout − margin`, поиск берёт на 20 мс меньше, поэтому
  любой потолок ≥ 380 мс уже ничего не добавляет. 400 выбран потому, что в
  миттельшпиле слой 11 требует 1,25–1,30 млн узлов и недостижим, а в эндшпиле
  запас доигрывает слой и меняет 2 решения из 20. Потолки 165 и 250 мс панель не
  прошли — менять число без панели нельзя.
- Диагностика: дроп-ин `snake.service.d/10-stats.conf` с
  `Environment=SNAKE_SEARCH_STATS=1`. Арена заголовок не читает, стоимость
  нулевая, а журнал прокси пишет задержку и глубину одной строкой.
- `SNAKE_VERSION` в юните/drop-in обновляют при каждой выкладке: `GET /` отдаёт
  именно его, и это единственный способ проверить выкладку вопросом боту.

## 7. Проверка после выкладки

```sh
systemctl is-active snake.service caddy
curl -s -m 3 http://127.0.0.1:8080/                       # версия и политика
curl -s -m 5 -X POST -H 'Content-Type: application/json' \
     -d @typical.json http://127.0.0.1:8080/move          # {"move":"…"}
tr '\0' '\n' < /proc/$(systemctl show -p MainPID --value snake.service)/environ | grep SNAKE
journalctl -u caddy --no-pager -o cat | grep http.log.access | tail -3
```

Замер на одном ядре, как у сервиса (`taskset -c 1`, 300 запросов `/move` по
кругу с keep-alive) — единственный способ увидеть то, что увидит арена.
Ориентиры проверенного хоста (2 vCPU Zen 2, 180 мс): p50 180,7 / p99 180,9 /
max 181,0 мс, 311 тыс. узлов на ход, глубина 9. Десктоп при том же бюджете видел
744 тыс. узлов и глубину 10: бюджет 500 мс эту разницу не выкупает, зато
увеличивает риск таймаута.

## 8. Откат

Копия предыдущего бинаря всегда лежит рядом:

```sh
cp /opt/snake/snake-duels /opt/snake/snake-duels.prev     # перед выкладкой
install -m 755 /opt/snake/snake-duels.prev /opt/snake/snake-duels
systemctl restart snake.service
```

Смена потолка без пересборки — правка `Environment=SNAKE_BUDGET_MS=` в юните или
drop-in, затем `systemctl daemon-reload && systemctl restart snake.service`.
`SNAKE_POLICY`, `SNAKE_BIND`, `SNAKE_NODES`, `SNAKE_WEIGHTS` читаются на старте
процесса, поэтому «переключить плечо» — это тоже одна строка и перезапуск.

## 9. Что проверить на новом хосте до арены

1. `GET /` отдаёт ожидаемую версию и политику.
2. `POST /move` на реальной дуэльной позиции отвечает легальным ходом за
   предсказуемое время (см. `tools/bench_move.py` на самом хосте: замер с
   рабочей станции через сеть не заменяет замер на хосте).
3. Одновременных 1/3/5/8 заявок (`tools/concurrency_probe.py`) — ни одного
   ответа ≥ 500 мс.
4. `objdump -d` не содержит AVX-512, если хост старше сборочной машины.
5. Все четыре режима арены получают ответ (`multi-v1`), а не `422` — это видно по
   журналу и по файлам `reject-*.json` в `StateDirectory`.
