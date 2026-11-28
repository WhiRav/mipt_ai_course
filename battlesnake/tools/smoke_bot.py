"""Exercise the release bot over HTTP, then run a full local CLI duel."""

import json
import os
import selectors
import subprocess
import tempfile
from contextlib import ExitStack
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
BOT = ROOT / "target/release/snake-duels"
CLI = ROOT / ".local/bin/battlesnake"


def check(condition, message):
    if not condition:
        raise SystemExit(message)


def start_bot(stack, policy="m1", cpu=None, *, executable=BOT, diagnostics=False):
    cmd = [str(executable)] if cpu is None else ["taskset", "-c", str(cpu), str(executable)]
    env = {**os.environ, "SNAKE_BIND": "127.0.0.1:0"}
    env.pop("SNAKE_POLICY", None)
    env.pop("SNAKE_SEARCH_STATS", None)
    if diagnostics:
        env["SNAKE_SEARCH_STATS"] = "1"
    if policy is not None:
        env["SNAKE_POLICY"] = policy
    bot = stack.enter_context(subprocess.Popen(
        cmd, env=env,
        stderr=subprocess.PIPE, text=True,
    ))
    stack.callback(bot.terminate)
    with selectors.DefaultSelector() as selector:
        selector.register(bot.stderr, selectors.EVENT_READ)
        check(selector.select(5), "Bot did not announce its address")
    line = bot.stderr.readline().strip()
    prefix = "snake-duels listening on 127.0.0.1:"
    check(line.startswith(prefix), f"Unexpected startup line: {line}")
    if cpu is not None:
        tasks = Path(f"/proc/{bot.pid}/task")
        check(all(os.sched_getaffinity(int(tid.name)) == {cpu} for tid in tasks.iterdir()),
              "Unexpected server CPU affinity")
    return "http://127.0.0.1:" + line.removeprefix(prefix)


def request(url, path, payload=None, status=200):
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(url + path, data=data, headers={"Content-Type": "application/json"})
    try:
        response = urlopen(req, timeout=2)
    except HTTPError as exc:
        response = exc
    with response:
        check(response.status == status, f"{path}: expected HTTP {status}, got {response.status}")
        check(response.headers.get_content_type() == "application/json", f"{path}: expected JSON")
        return json.load(response)


def snake(name, health, coords):
    body = [{"x": x, "y": y} for x, y in coords]
    return {"id": name, "name": name, "health": health, "body": body, "head": body[0], "length": len(body)}


def position(game, you, them, food):
    return {
        "game": {"id": game, "ruleset": {"name": "standard", "version": "cli", "settings": {"hazardDamagePerTurn": 14}}, "timeout": 500, "map": "standard", "source": ""},
        "turn": 12,
        "board": {"width": 11, "height": 11, "snakes": [you, them], "food": [{"x": food[0], "y": food[1]}], "hazards": []},
        "you": you,
    }


def contract(url):
    check(request(url, "/")["apiversion"] == "1", "Unexpected API version")
    opponent = snake("opponent", 100, [(6, 6), (6, 5), (6, 4)])
    a = position("a", snake("you", 1, [(0, 0), (0, 1), (0, 2)]), opponent, (1, 0))
    b = position("b", snake("you", 1, [(10, 10), (10, 9), (10, 8)]), opponent, (9, 10))
    for payload in (a, b):
        check(request(url, "/start", {**payload, "turn": 0}) == {}, "Unexpected /start body")
    for payload, expected in ((a, "right"), (b, "left"), ({**a, "turn": 13}, "right")):
        check(request(url, "/move", payload) == {"move": expected}, "Wrong move for interleaved game")
    forced_loss = {**a, "board": {**a["board"], "food": []}}
    check(request(url, "/move", forced_loss) == {"move": "up"}, "Non-deterministic forced-loss fallback")
    terminal = {**a, "board": {**a["board"], "snakes": [a["you"]]}}
    check(request(url, "/move", terminal) == {"move": "right"}, "CLI final move rejected")
    for payload in (terminal, b):
        check(request(url, "/end", payload) == {}, "Unexpected /end body")
    request(url, "/move", {}, status=422)
    print("Bot HTTP contract OK: lifecycle, interleaved games, forced loss, final turn, invalid payload")


def match(url_a, url_b, directory):
    config = directory / "cli.yaml"
    config.write_text("{}\n", encoding="utf-8")
    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)
    replay = artifacts / "m1-duel-42.jsonl"
    cmd = [str(CLI), "--config", str(config), "play", "-W", "11", "-H", "11",
           "-g", "standard", "-m", "standard", "-t", "500", "--seed", "42",
           "--name", "mvp-a", "--url", url_a, "--name", "mvp-b", "--url", url_b,
           "--output", str(replay)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    log = result.stdout + result.stderr
    (artifacts / "m1-duel-42.log").write_text(log, encoding="utf-8")
    check(result.returncode == 0 and "Game completed" in log
          and not any(line.startswith(("WARN", "ERROR")) for line in log.splitlines()), log)
    game, *frames, outcome = [json.loads(line) for line in replay.read_text().splitlines()]
    check(game["timeout"] == 500 and frames and frames[0]["turn"] == 0
          and len(frames[0]["board"]["snakes"]) == 2 and isinstance(outcome["isDraw"], bool),
          "Unexpected CLI replay")
    starts = {s["name"]: s["head"] for s in frames[0]["board"]["snakes"]}
    print(f"CLI duel OK (seed 42, {len(frames)} frames), start={starts}, result={outcome}")
    print(f"Replay: {replay.relative_to(ROOT)}")


def main():
    check(BOT.is_file(), "Build the release bot first: cargo build --release --locked")
    with ExitStack() as stack:
        directory = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        url_a, url_b = start_bot(stack), start_bot(stack)
        contract(url_a)
        # The full CLI duel needs the pinned simulator in `.local/bin`
        # (`sh tools/bootstrap-cli.sh`, Go required). The HTTP contract above is
        # the part that must never be skipped.
        if CLI.is_file():
            match(url_a, url_b, directory)
        else:
            print("CLI duel skipped: no .local/bin/battlesnake (run sh tools/bootstrap-cli.sh)")


if __name__ == "__main__":
    main()
