"""Run the predeclared local M2 paired experiment; never retry a leg."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import random
import subprocess
import tempfile

from smoke_bot import BOT, ROOT, start_bot

CLI = ROOT / '.local/bin/battlesnake-paired'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_match(path):
    header, start, *_, end = [json.loads(line) for line in path.read_text().splitlines()]
    board = start['board']
    players = {s['name']: s for s in board['snakes']}
    if header['ruleset']['name'] != 'standard' or header['map'] != 'standard' or header['timeout'] != 500 or start['turn'] != 0 or (board['width'], board['height']) != (11, 11) or set(players) != {'candidate', 'reference'}:
        raise ValueError('unexpected starting board')
    order = sorted(players, key=lambda name: (players[name]['head']['x'], players[name]['head']['y']))
    start_key = [board['food'], board['hazards'], [(players[name]['body'], players[name]['health']) for name in order]]
    if end.get('isDraw') is True:
        outcome = 'D'
    elif end.get('isDraw') is False and end.get('winnerName') in players and end.get('winnerId') == players[end['winnerName']]['id']:
        outcome = 'W' if end['winnerName'] == 'candidate' else 'L'
    else:
        raise ValueError('invalid terminal result')
    return {'start': order, 'board_key': start_key, 'outcome': outcome}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=['dev', 'holdout'])
    args = parser.parse_args()
    cfg = json.loads((ROOT / 'config/m2.json').read_text())
    artifacts = ROOT / 'artifacts'
    artifacts.mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=f'm2-{args.split}-', dir=artifacts))
    config = output / 'cli.yaml'
    config.write_text('{}\n')
    results = []
    counts = Counter()
    with ExitStack() as stack:
        urls = {role: start_bot(stack, cfg[role]) for role in ('candidate', 'reference')}
        for seed_index, seed in enumerate(cfg[args.split]):
            legs = []
            for leg in (0, 1) if seed_index % 2 == 0 else (1, 0):
                order = ['candidate', 'reference'][::1 if leg == 0 else -1]
                base = output / f'{seed}-{leg}'
                replay = base.with_suffix('.jsonl')
                cmd = [str(CLI), '--config', str(config), 'play', '-W', '11', '-H', '11', '-g', 'standard', '-m', 'standard', '-t', '500', '--foodSpawnChance', '15', '--minimumFood', '1', '--hazardDamagePerTurn', '14', '--seed', str(seed), '--output', str(replay)]
                for name in order:
                    cmd.extend(['--name', name, '--url', urls[name]])
                record = {'seed': seed, 'leg': leg, 'cmd': cmd, 'replay': replay.name}
                with base.with_suffix('.log').open('w') as log:
                    try:
                        status = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=15).returncode
                    except subprocess.TimeoutExpired:
                        status = 'watchdog'
                record['status'] = status
                log = base.with_suffix('.log').read_text()
                warnings = [line for line in log.splitlines() if line.startswith(('WARN', 'ERROR'))]
                record['warnings'] = warnings
                record['timeouts'] = log.lower().count('client.timeout exceeded') + int(status == 'watchdog')
                try:
                    record.update(read_match(replay))
                    if status != 0 or warnings or 'Game completed' not in log:
                        raise ValueError('match/API failure; see log')
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    record['error'] = str(exc)
                legs.append(record)
            paired = (all('error' not in leg for leg in legs)
                      and legs[0]['start'] == legs[1]['start'][::-1]
                      and legs[0]['board_key'] == legs[1]['board_key'])
            if paired:
                counts.update(leg['outcome'] for leg in legs)
            results.append({'seed': seed, 'paired': paired, 'legs': legs})
    scores = [sum({'W': 1, 'D': 0.5, 'L': 0}[leg['outcome']] for leg in pair['legs']) / 2
              for pair in results if pair['paired']]
    complete = len(scores) == len(cfg[args.split])
    ci = None
    if complete:
        rng = random.Random(20261123)
        means = sorted(sum(rng.choices(scores, k=len(scores))) / len(scores) for _ in range(10000))
        ci = [means[249], means[9749]]
    summary = {'split': args.split, 'policies': {k: cfg[k] for k in ('reference', 'candidate')},
               'w_d_l': {k: counts[k] for k in 'WDL'}, 'paired': len(scores), 'planned_pairs': len(results),
               'errors': sum('error' in leg for pair in results for leg in pair['legs']),
               'timeouts': sum(leg['timeouts'] for pair in results for leg in pair['legs']),
               'points_fraction': sum(scores) / len(scores) if scores else None, 'ci95': ci,
               'promote': args.split == 'holdout' and complete and ci[0] > 0.5,
               'bot_sha256': digest(BOT), 'cli_sha256': digest(CLI)}
    (output / 'results.json').write_text(json.dumps({'summary': summary, 'pairs': results}, indent=2) + '\n')
    print(json.dumps(summary, indent=2), output.relative_to(ROOT))
    return int(not complete)


if __name__ == '__main__':
    raise SystemExit(main())
