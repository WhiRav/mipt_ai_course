"""Send the same `/move` body to one server from N clients at once.

The arena runs several games in parallel and often sends their moves within the
same millisecond, so a server that answers one request at a time serialises the
queue: measured on the deployed binary, three concurrent requests answered in
182, 362 and 542 ms, and everything past 500 ms is recorded as a timeout. This
probe is how that queue was found and how the fix is checked; keep the driver
off the bot's cores (`--driver-cpu`) or the client steals the budget it measures.

    python3 tools/concurrency_probe.py --url http://127.0.0.1:8080 --concurrency 1,3,5
    python3 tools/concurrency_probe.py --port 8098 --driver-cpu 12 --search-stats
"""
import argparse
from http.client import HTTPConnection
import os
import statistics
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_move import fixtures


def run(host, port, body, concurrency, timeout):
    """One keep-alive connection per client, started together, all timed."""
    latencies = [0.0] * concurrency
    headers = [''] * concurrency
    start = threading.Barrier(concurrency + 1)

    def client(index):
        connection = HTTPConnection(host, port, timeout=timeout)
        start.wait()
        began = time.perf_counter()
        connection.request('POST', '/move', body=body,
                           headers={'Content-Type': 'application/json'})
        response = connection.getresponse()
        response.read()
        latencies[index] = (time.perf_counter() - began) * 1000
        headers[index] = response.getheader('x-snake-search') or ''
        connection.close()

    threads = [threading.Thread(target=client, args=(index,)) for index in range(concurrency)]
    for thread in threads:
        thread.start()
    began = time.perf_counter()
    start.wait()
    for thread in threads:
        thread.join()
    return latencies, (time.perf_counter() - began) * 1000, headers


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--position', default='typical_11x11',
                        help='fixture from tools/bench_move.py')
    parser.add_argument('--concurrency', default='1,2,3,5',
                        help='comma separated client counts')
    parser.add_argument('--repeat', type=int, default=3, help='runs per client count')
    parser.add_argument('--timeout', type=float, default=10.0)
    parser.add_argument('--driver-cpu', type=int, help='pin the clients to this CPU')
    parser.add_argument('--search-stats', action='store_true',
                        help='also print the node count each client was answered with')
    args = parser.parse_args()
    if args.driver_cpu is not None:
        os.sched_setaffinity(0, {args.driver_cpu})

    boards = fixtures()
    if args.position not in boards:
        raise SystemExit(f'unknown position {args.position}; have {", ".join(boards)}')
    body = __import__('json').dumps(boards[args.position]).encode()

    print(f'{args.position}: worst answer per run, then the median of {args.repeat} runs')
    for count in [int(part) for part in args.concurrency.split(',')]:
        worst = []
        for _ in range(args.repeat):
            latencies, _, headers = run(args.host, args.port, body, count, args.timeout)
            worst.append(max(latencies))
            if args.search_stats:
                nodes = [header.split(',')[1] if ',' in header else '?' for header in headers]
                print('    ' + ' | '.join(f'{ms:.0f} ms, {node} nodes'
                                          for ms, node in zip(sorted(latencies), nodes)))
        print(f'  {count:2d} clients: worst {statistics.median(worst):.0f} ms '
              f'(runs: {", ".join(f"{value:.0f}" for value in worst)})')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
