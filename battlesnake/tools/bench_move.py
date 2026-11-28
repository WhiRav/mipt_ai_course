"""Measure full loopback /move latency with the release server pinned to one CPU."""
import argparse
from collections import Counter
from contextlib import ExitStack
from http.client import HTTPConnection, HTTPException
import json
import math
import os
from pathlib import Path
import subprocess
import time
from urllib.parse import urlsplit

from arms import DEFAULT_POLICY, POLICIES
from match_m2 import digest
from smoke_bot import BOT, ROOT, position, snake, start_bot

SEARCH_STOPS = {'complete', 'nodes', 'deadline', 'short-timeout', 'root-guard', 'not-searched'}
# Upper bounds for the diagnostics header. They exist to catch nonsense, not to
# cap play: the default arm at 180 ms finishes about 1.2 M nodes, and a faster
# build finishes more of the same tree, so the ceiling sits well above today's
# numbers and moves only when a real arm goes past it.
MAX_DEPTH = 14
MAX_NODES = 8_000_000


def fixtures():
    typical = position('bench-typical', snake('a', 65, [(4, 3), (4, 2), (4, 1)]),
                       snake('b', 72, [(7, 7), (8, 7), (9, 7)]), (9, 4))
    # Long contiguous bodies on a larger board exercise the evaluator's upper size bound.
    def serpentine(first):
        return [(x, y) for y in range(first, first + 12)
                for x in (range(1, 63) if y % 2 == 0 else range(62, 0, -1))]
    dense = position('bench-heavy', snake('a', 24, serpentine(10)),
                     snake('b', 30, serpentine(40)), (60, 8))
    dense['board'].update(width=64, height=64)
    tactical = position('bench-contested', snake('a', 17, [(4, 5), (4, 4), (3, 4), (2, 4)]),
                        snake('b', 30, [(6, 5), (6, 4), (7, 4), (8, 4)]), (5, 5))
    short = {**tactical, 'game': {**tactical['game'], 'timeout': 1}}
    return {'typical_11x11': typical, 'contested_11x11': tactical,
            'fallback_1ms': short, 'stress_64x64': dense}


def search_stats(response):
    depth, nodes, micros, stop = response.headers['x-snake-search'].split(',')
    depth, nodes, micros = int(depth), int(nodes), int(micros)
    if not (0 <= depth <= MAX_DEPTH and 0 <= nodes <= MAX_NODES and micros >= 0 and stop in SEARCH_STOPS):
        raise ValueError('invalid search stats')
    return depth, nodes, micros, stop


def probe(conn, body, samples, counts, diagnostics=None):
    start = time.perf_counter_ns()
    try:
        conn.request('POST', '/move', body, {'Content-Type': 'application/json'})
        response = conn.getresponse()
        data = response.read()
    except TimeoutError:
        counts['timeout'] += 1
        conn.close()
        return
    except (OSError, HTTPException):
        counts['transport'] += 1
        conn.close()
        return
    elapsed = (time.perf_counter_ns() - start) / 1e6
    samples.append(elapsed)
    counts['at_or_over_500ms'] += elapsed >= 500
    try:
        if (response.status != 200 or response.headers.get_content_type() != 'application/json'
                or json.loads(data).get('move') not in ('up', 'right', 'down', 'left')):
            counts['invalid'] += 1
    except (ValueError, AttributeError):
        counts['invalid'] += 1
    if diagnostics is not None:
        try:
            diagnostics.append(search_stats(response))
        except (ValueError, AttributeError):
            counts['diagnostics_invalid'] += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bot-cpu', type=int, required=True)
    parser.add_argument('--driver-cpu', type=int, required=True)
    parser.add_argument('--policy', default=DEFAULT_POLICY, choices=list(POLICIES))
    parser.add_argument('--bot', type=Path, default=BOT)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--strong-fixtures', action='store_true')
    parser.add_argument('--diagnostics', action='store_true')
    args = parser.parse_args()
    topology = subprocess.check_output(['lscpu', '-p=CPU,CORE,SOCKET'], text=True)
    cores = {int(cpu): (core, socket) for cpu, core, socket in
             (row.split(',') for row in topology.splitlines() if not row.startswith('#'))}
    if not {args.bot_cpu, args.driver_cpu} <= os.sched_getaffinity(0) or cores[args.bot_cpu] == cores[args.driver_cpu]:
        parser.error('select allowed CPUs on different physical cores')
    os.sched_setaffinity(0, {args.driver_cpu})
    # taskset cannot start a process on a CPU forbidden by the cgroup, which was checked above.
    executable = args.bot.resolve(strict=True)
    def serve(stack):
        return urlsplit(start_bot(stack, args.policy, args.bot_cpu, executable=executable,
                                   diagnostics=args.diagnostics)).port

    boards = fixtures()
    if args.strong_fixtures:
        edge = json.loads((ROOT / 'tests/fixtures/strong-edge.json').read_text())
        for turn, board in edge.items():
            boards['boundary_' + turn] = {'turn': int(turn), 'board': board, 'you': {'id': 'candidate'},
                                           'game': {'timeout': 500, 'ruleset': {'name': 'standard', 'settings': {'hazardDamagePerTurn': 14}}}}
    report = {'diagnostics': args.diagnostics, 'policy': args.policy, 'bot_cpu': args.bot_cpu, 'driver_cpu': args.driver_cpu,
              'core_socket': {cpu: cores[cpu] for cpu in (args.bot_cpu, args.driver_cpu)},
              'cpu_model': next(line.split(':', 1)[1].strip() for line in open('/proc/cpuinfo') if line.startswith('model name')),
              'bot_sha256': digest(executable), 'cohorts': []}
    for label, payload in boards.items():
        body = json.dumps(payload).encode()
        for mode, count in [('cold_new_process', 30), ('warm_keepalive', 1000)]:
            samples, counters = [], Counter(dict(timeout=0, invalid=0, transport=0, at_or_over_500ms=0))
            if args.diagnostics:
                counters['diagnostics_invalid'] = 0
            warmup_counts = counters.copy()
            stats = [] if args.diagnostics else None
            with ExitStack() as stack:
                if mode == 'warm_keepalive':
                    port = serve(stack)
                    conn = HTTPConnection('127.0.0.1', port, timeout=1)
                    stack.callback(conn.close)
                    for _ in range(50):
                        probe(conn, body, [], warmup_counts, [] if args.diagnostics else None)
                for _ in range(count):
                    if mode == 'warm_keepalive':
                        probe(conn, body, samples, counters, stats)
                    else:
                        with ExitStack() as cold:
                            port = serve(cold)
                            conn = HTTPConnection('127.0.0.1', port, timeout=1)
                            cold.callback(conn.close)
                            probe(conn, body, samples, counters, stats)
            samples.sort()
            ms = {name: samples[math.ceil(len(samples) * q) - 1] if samples else None
                  for name, q in [('p50', .5), ('p95', .95), ('p99', .99), ('max', 1)]}
            report['cohorts'].append({'fixture': label, 'mode': mode, 'attempted': count, 'completed': len(samples),
                                      'ms': ms, 'warmup_errors': dict(warmup_counts), **counters})
            if stats is not None:
                report['cohorts'][-1]['search'] = {
                    'depth': dict(sorted(Counter(row[0] for row in stats).items())),
                    'stop': dict(sorted(Counter(row[3] for row in stats).items())),
                    'max_nodes': max((row[1] for row in stats), default=None),
                    'max_us': max((row[2] for row in stats), default=None),
                }
    destination = args.output or ROOT / 'artifacts' / f'm2-latency-{args.policy}.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    return int(any(row[k] or row['warmup_errors'][k] for row in report['cohorts'] for k in counters))


if __name__ == '__main__':
    raise SystemExit(main())
