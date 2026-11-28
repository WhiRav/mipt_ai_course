"""Version and provenance for a release package.

A package must say *which build it is* and *which build produced each number
in it*. Three facts make the first half impossible to fake by copying a file:
the build number (commit count), the source tree hash, and the binary
checksum. The second half is the old failure: four packages in `dist/` carried
the same panel and the same latency line because `package_release.sh` had them
hard-coded as literals.

So a measurement is never copied silently. Every entry in `measured` names the
build it came from and says whether it applies to this one:

    "latency_one_core": {
      "claim": "p99 181.3 ms, max 182.1 ms, ...",
      "numbers": {"p99_ms": 181.3, "max_ms": 182.1, "cohorts": 8, ...},
      "measured_on": "340dfc5",            # short commit of that binary
      "kind": "bench",                     # bench | panel | inherited | none
      "applies_to_this_build": true,
      "source": null,                      # artifact path when one exists
      "note": "..."
    }

`kind: "none"` with `claim: null` is the honest entry for "nothing has been
measured on this binary"; the note keeps the last known number for context,
without pretending it belongs here.

    python3 tools/manifest.py write --dist dist/snake-duels-0.1.0-abc1234 \
        --policy joint-apex-late --bench /tmp/release-bench.json
    python3 tools/manifest.py check dist/snake-duels-0.1.0-abc1234 --strict
    python3 tools/manifest.py backfill dist/snake-duels-0.1.0-*
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from hashlib import sha256

SCHEMA = 2
LEDGER_SCHEMA = 1
KINDS = ('bench', 'panel', 'declared', 'none')
ROOT = Path(__file__).resolve().parent.parent


def git(repo, *args, check=True):
    result = subprocess.run(['git', *args], cwd=str(repo), capture_output=True, text=True)
    if check and result.returncode != 0:
        raise SystemExit('git %s failed in %s: %s' % (' '.join(args), repo,
                                                      result.stderr.strip() or result.stdout.strip()))
    return result.stdout


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def build_facts(repo, rev='HEAD'):
    """Everything about the source that a copied manifest cannot reproduce."""
    commit = git(repo, 'rev-parse', '--verify', rev + '^{commit}').strip()
    return {
        'number': int(git(repo, 'rev-list', '--count', rev).strip()),
        'commit': commit,
        'short': git(repo, 'rev-parse', '--short=7', rev).strip(),
        'tree': git(repo, 'rev-parse', rev + '^{tree}').strip(),
        'subject': git(repo, 'show', '-s', '--format=%s', rev).strip(),
        'committed_at': git(repo, 'show', '-s', '--format=%cI', rev).strip(),
    }


def release_label(version, number, short):
    """`0.2.0+build.241.835afaa` — semver build metadata, sortable and pinned."""
    return '%s+build.%d.%s' % (version, number, short)


def parse_version(text):
    parts = str(text).split('.')
    if len(parts) != 3 or not all(part.isdigit() for part in parts):
        raise SystemExit('version %r is not major.minor.patch' % text)
    return tuple(int(part) for part in parts)


def next_version(previous, floor):
    """One minor step per release, patch reset to 0.

    `Cargo.toml` is a floor, not the label: the crate keeps its own version, and
    the release version grows by a minor number for every package. A deliberate
    bump in `Cargo.toml` above the counter wins, so a human can still declare
    `0.5.0` without editing the ledger.
    """
    if parse_version(floor) > parse_version(previous):
        return floor
    major, minor, _patch = parse_version(previous)
    return '%d.%d.0' % (major, minor + 1)


def measurement(claim=None, measured_on=None, kind='none', source=None, note=None,
                numbers=None, build_short=None):
    if kind not in KINDS:
        raise SystemExit('unknown measurement kind %r; expected one of %s' % (kind, KINDS))
    if kind == 'none':
        if claim is not None or measured_on is not None:
            raise SystemExit('a "none" measurement cannot carry a claim or a build; '
                             'put the old number in note')
    elif claim is None:
        raise SystemExit('a %r measurement needs a claim' % kind)
    elif kind == 'declared' and measured_on is not None:
        raise SystemExit('a "declared" measurement has no recorded build; '
                         'use kind "bench" or "panel" when the build is known')
    elif kind in ('bench', 'panel') and measured_on is None:
        raise SystemExit('a %r measurement must name the build it was measured on' % kind)
    entry = {
        'claim': claim,
        'measured_on': measured_on,
        'kind': kind,
        'applies_to_this_build': bool(measured_on and build_short and measured_on == build_short),
        'source': source,
    }
    if numbers:
        entry['numbers'] = numbers
    if note:
        entry['note'] = note
    return entry


def bench_measurement(path, build_short):
    """A bench JSON is only evidence for the binary whose checksum it records."""
    report = json.loads(Path(path).read_text())
    cohorts = report.get('cohorts') or []
    if not cohorts:
        raise SystemExit('%s has no cohorts; it is not a bench report' % path)
    p99 = max(row['ms']['p99'] for row in cohorts if row.get('ms', {}).get('p99'))
    peak = max(row['ms']['max'] for row in cohorts if row.get('ms', {}).get('max'))
    late = sum(row.get('at_or_over_500ms') or 0 for row in cohorts)
    faults = sum((row.get('timeout') or 0) + (row.get('invalid') or 0)
                 + (row.get('transport') or 0) for row in cohorts)
    claim = ('p99 %.1f ms, max %.1f ms, %d responses >=500 ms, %d timeout/invalid/transport '
             'over %d cohorts of this binary' % (p99, peak, late, faults, len(cohorts)))
    numbers = {
        'p99_ms': round(p99, 1),
        'max_ms': round(peak, 1),
        'at_or_over_500_ms': late,
        'faults': faults,
        'cohorts': len(cohorts),
        'requests': sum(row.get('attempted') or row.get('completed') or 0 for row in cohorts),
        'policy': report.get('policy'),
        'bot_cpu': report.get('bot_cpu'),
        'driver_cpu': report.get('driver_cpu'),
    }
    note = ('measured on this binary: the report names its checksum'
            if report.get('bot_sha256') == build_short else None)
    return measurement(claim=claim, measured_on=build_short, kind='bench', source=str(path),
                       note=note, numbers=numbers, build_short=build_short), report


def panel_measurement(path, build_short, packed_sha, panel_on=None):
    """Attach a panel only when it ran on the binary being packaged."""
    data = {}
    if Path(path).is_file():
        try:
            data = json.loads(Path(path).read_text())
        except json.JSONDecodeError:
            data = {}
    recorded = (data.get('bot_sha256') or data.get('sha256') or panel_on)
    if isinstance(recorded, dict):                       # config/panels/*.json shape
        recorded = list(recorded.values())[0] if recorded else None
    if not recorded:
        raise SystemExit('%s records no binary checksum; pass --panel-on <commit-short> '
                         'to state which build it measured' % path)
    if isinstance(recorded, str) and len(recorded) == 64:
        same = recorded == packed_sha
    else:
        same = str(recorded).startswith(build_short) or build_short.startswith(str(recorded))
    if not same:
        raise SystemExit('panel %s was measured on %s, not on this build (%s); '
                         'a panel from another binary is not evidence here'
                         % (path, recorded, build_short))
    verdict = data.get('verdict') or data.get('recommendation') or 'declared panel'
    return measurement(claim=str(verdict), measured_on=build_short, kind='panel',
                       source=str(path), note='panel ran on this binary', build_short=build_short)


def load_ledger(path):
    if path.is_file():
        return json.loads(path.read_text())
    return {'schema': LEDGER_SCHEMA, 'builds': []}


def save_ledger(path, ledger):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ledger, indent=2) + '\n')


def ledger_entry(manifest, sequence, backfilled=False):
    measured = {name: entry.get('measured_on') for name, entry in manifest['measured'].items()}
    return {
        'sequence': sequence,
        'version': manifest['version'],
        'release': manifest['release'],
        'number': manifest['build']['number'],
        'commit': manifest['build']['commit'],
        'short': manifest['build']['short'],
        'tree': manifest['build']['tree'],
        'built_at': manifest['build']['built_at'],
        'binary_sha256': manifest['binary_sha256'],
        'binary_bytes': manifest['binary_bytes'],
        'policy': manifest['policy'],
        'measured_on': measured,
        'backfilled': backfilled,
        'version_allocated': str(manifest['build'].get('version_source') or '').startswith('minor bump'),
    }


def assemble(*, version, facts, policy, binary, rustc, target_cpu, measured, notes,
             backfilled=False, built_at=None, crate_version=None, version_source=None):
    data = Path(binary).read_bytes()
    return {
        'schema': SCHEMA,
        'release': release_label(version, facts['number'], facts['short']),
        'version': version,
        'build': {
            'number': facts['number'],
            'commit': facts['commit'],
            'short': facts['short'],
            'tree': facts['tree'],
            'subject': facts['subject'],
            'built_at': built_at or datetime.now().astimezone().isoformat(timespec='seconds'),
            'committed_at': facts['committed_at'],
            'dirty': False,
            'profile': 'release',
            'rustc': rustc,
            'target_cpu': target_cpu,
            'crate_version': crate_version or version,
            'version_source': version_source or 'Cargo.toml',
            'packaged_by': 'tools/package_release.sh',
            'backfilled': backfilled,
        },
        'policy': policy,
        'binary_sha256': sha256(data).hexdigest(),
        'binary_bytes': len(data),
        'start_command': ('SNAKE_VERSION=%s SNAKE_POLICY=%s SNAKE_BIND=127.0.0.1:8080 '
                          '<install-root>/current/snake-duels' % (version, policy)),
        'defaults': {
            'budget_ms': 180,
            'budget_override': 'SNAKE_BUDGET_MS (unset in production)',
            'search_stats': 'SNAKE_SEARCH_STATS=1 enables the x-snake-search header; leave it off under load',
            'rollback_policy': 'SNAKE_POLICY=joint-d4-voronoi',
            'version_env': 'SNAKE_VERSION sets the label GET / reports; the unit takes it from this manifest',
        },
        'measured': measured,
        'notes': notes,
    }


def summary(manifest):
    """One line an operator reads before deploying."""
    rows = []
    for name, entry in manifest['measured'].items():
        if entry['applies_to_this_build']:
            rows.append('%s=this-build' % name)
        elif entry['measured_on']:
            rows.append('%s=%s' % (name, entry['measured_on']))
        elif entry['kind'] == 'declared':
            rows.append('%s=unproven' % name)
        else:
            rows.append('%s=none' % name)
    return 'release %s (build %d, tree %s): %s' % (
        manifest['release'], manifest['build']['number'],
        manifest['build']['tree'][:12], ', '.join(rows))


def default_measured(build_short):
    """What a fresh package honestly knows: nothing but what it measured itself."""
    return {
        'apex_duels': measurement(
            kind='none', build_short=build_short,
            note=('no panel has been declared for this build. The last declared panel was '
                  '23/64 = 35.9% against Apex on blocks 91001-91032, both sides; it was '
                  'measured before 2026-11-25 and has not been re-run since, so it is not '
                  'evidence for this binary. See docs/learning/ideas/'
                  '2026-11-27-incomplete-panel-promotes.md.')),
        'snork_flood': measurement(
            kind='none', build_short=build_short,
            note=('last declared result was 28/56 = 50.0% on the same blocks, 4 excluded '
                  'because the rival did not answer; the build that produced it was never '
                  'recorded, so it does not apply here.')),
    }


# --------------------------------------------------------------------- write
def cargo_version(repo):
    for line in (repo / 'Cargo.toml').read_text().splitlines():
        if line.startswith('version'):
            return line.split('"')[1]
    raise SystemExit('no version line in %s/Cargo.toml' % repo)


def row_version(row):
    """The version a ledger row carries; older rows only had the release label."""
    return row.get('version') or str(row.get('release') or '0.0.0').split('+')[0]


def last_version(ledger):
    """Highest release version already written, or 0.0.0 for a fresh ledger."""
    return max([row_version(row) for row in ledger['builds']] or ['0.0.0'], key=parse_version)


def cmd_next_version(args):
    print(next_version(last_version(load_ledger(Path(args.ledger))), cargo_version(Path(args.repo).resolve())))
    return 0


def cmd_write(args):
    repo = Path(args.repo).resolve()
    binary = Path(args.dist) / 'snake-duels'
    if not binary.is_file():
        raise SystemExit('%s not found; run package_release.sh, not this tool, to build' % binary)
    ledger_path = Path(args.ledger)
    ledger = load_ledger(ledger_path)
    facts = build_facts(repo, args.commit)
    floor = cargo_version(repo)
    previous = last_version(ledger)
    if args.version:
        if parse_version(args.version) <= parse_version(previous):
            raise SystemExit('--version %s does not grow past the last release %s; the minor '
                             'number steps forward on every package' % (args.version, previous))
        version = args.version
        version_source = 'explicit --version'
    else:
        version = next_version(previous, floor)
        version_source = ('minor bump past %s; Cargo.toml floor %s' % (previous, floor))
    measured = default_measured(facts['short'])
    if args.bench:
        entry, report = bench_measurement(args.bench, facts['short'])
        if report.get('bot_sha256') and report['bot_sha256'] != digest(binary):
            raise SystemExit('bench %s measured %s, but the package is %s; '
                             'a latency from another binary is not packaged'
                             % (args.bench, report['bot_sha256'][:12], digest(binary)[:12]))
        measured['latency_one_core'] = entry
    else:
        measured['latency_one_core'] = measurement(
            kind='none', build_short=facts['short'],
            note='packaged without --bench; run tools/bench_move.py on this binary before deploy')
    if args.panel:
        measured['apex_duels'] = panel_measurement(args.panel, facts['short'], digest(binary),
                                                  args.panel_on)
    rustc = subprocess.run(['rustc', '--version'], capture_output=True, text=True).stdout.strip() or 'unknown'
    manifest = assemble(version=version, facts=facts, policy=args.policy, binary=binary,
                        rustc=rustc, target_cpu=args.target_cpu, measured=measured,
                        crate_version=floor, version_source=version_source,
                        notes=['Local match results are not an arena position; the course '
                               'reference bots are still unavailable.',
                               'Re-run the latency bench on the target host before pointing '
                               'the arena at it.'])
    duplicate = next((row for row in ledger['builds']
                      if row['tree'] == facts['tree'] and row['binary_sha256'] == manifest['binary_sha256']),
                     None)
    sequence = max([row['sequence'] for row in ledger['builds']] or [0]) + 1
    manifest['build']['sequence'] = sequence
    (Path(args.dist) / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (Path(args.dist) / 'SHA256SUMS').write_text('%s  snake-duels\n' % manifest['binary_sha256'])
    ledger['builds'].append(ledger_entry(manifest, sequence))
    save_ledger(ledger_path, ledger)
    print(summary(manifest))
    if duplicate:
        print('note: same source tree and binary as sequence %d (%s); this is a rebuild, '
              'not new code' % (duplicate['sequence'], duplicate['release']))
    print('wrote %s/manifest.json' % args.dist)
    return 0


# --------------------------------------------------------------------- check
def problems_for(dist, repo, strict=False):
    problems = []
    dist = Path(dist)
    path = dist / 'manifest.json'
    if not path.is_file():
        return ['%s: no manifest.json' % dist], None
    manifest = json.loads(path.read_text())
    if manifest.get('schema') != SCHEMA:
        return ['%s: schema %r, expected %d' % (dist, manifest.get('schema'), SCHEMA)], manifest
    binary = dist / 'snake-duels'
    if not binary.is_file():
        return ['%s: no snake-duels' % dist], manifest
    data = binary.read_bytes()
    actual = sha256(data).hexdigest()
    if manifest.get('binary_sha256') != actual:
        problems.append('binary checksum %s != manifest %s (a truncated copy looks like this)'
                        % (actual[:12], str(manifest.get('binary_sha256'))[:12]))
    if manifest.get('binary_bytes') != len(data):
        problems.append('binary size %d != manifest %r' % (len(data), manifest.get('binary_bytes')))

    build = manifest.get('build') or {}
    commit = build.get('commit')
    if not commit:
        return problems + ['manifest names no build.commit'], manifest
    try:
        facts = build_facts(repo, commit)
    except SystemExit:
        return problems + ['build.commit %s is not in this repository' % commit[:12]], manifest
    if build.get('short') != facts['short']:
        problems.append('build.short %r != git %r' % (build.get('short'), facts['short']))
    if build.get('tree') != facts['tree']:
        problems.append('build.tree %s != git tree %s of %s'
                        % (str(build.get('tree'))[:12], facts['tree'][:12], facts['short']))
    if build.get('number') != facts['number']:
        problems.append('build.number %r != git rev-list --count %d'
                        % (build.get('number'), facts['number']))
    expected = release_label(manifest.get('version'), facts['number'], facts['short'])
    if manifest.get('release') != expected:
        problems.append('release %r != %r' % (manifest.get('release'), expected))

    measured = manifest.get('measured') or {}
    if not measured:
        problems.append('measured is empty; say "none" instead of omitting it')
    for name, entry in measured.items():
        if not isinstance(entry, dict):
            problems.append('measured.%s is not an object' % name)
            continue
        for key in ('claim', 'measured_on', 'kind', 'applies_to_this_build'):
            if key not in entry:
                problems.append('measured.%s has no %s' % (name, key))
        kind = entry.get('kind')
        if kind not in KINDS:
            problems.append('measured.%s kind %r not in %s' % (name, kind, list(KINDS)))
        on = entry.get('measured_on')
        applies = bool(on and on == facts['short'])
        if entry.get('applies_to_this_build') != applies:
            problems.append('measured.%s applies_to_this_build=%r but measured_on=%r, build %s'
                            % (name, entry.get('applies_to_this_build'), on, facts['short']))
        if kind in ('bench', 'panel'):
            if not on:
                problems.append('measured.%s is a %s without a build' % (name, kind))
            elif on != facts['short']:
                problems.append('measured.%s is a %s from %s but this package is %s'
                                % (name, kind, on, facts['short']))
            if kind == 'bench' and not entry.get('numbers'):
                problems.append('measured.%s is a bench without numbers' % name)
        if kind == 'declared' and on is not None:
            problems.append('measured.%s is declared but names build %s; use bench or panel'
                            % (name, on))
        if kind == 'none' and entry.get('claim') is not None:
            problems.append('measured.%s is "none" but claims a value' % name)
    if strict:
        ledger_path = Path(dist).parent / 'BUILDS.json'
        ledger = load_ledger(ledger_path)
        row = next((row for row in ledger['builds']
                    if row.get('release') == manifest.get('release')), None)
        if row is None:
            # Two commits can share a binary when no Rust source changed; the
            # ledger keeps one row per package, so a release mismatch means this
            # package was never recorded, not that it is invalid.
            problems.append('no ledger entry in %s for release %r; run manifest.py write'
                            % (ledger_path, manifest.get('release')))
        if not build.get('backfilled'):
            # Growth is enforced between packages whose version came from the
            # counter. Backfilled packages and the first releases written before
            # the rule keep the crate version they were shipped with, and are not
            # rewritten: a shipped label is history, not a field to edit.
            earlier = [row for row in ledger['builds']
                       if row.get('sequence', 0) < build.get('sequence', 0)
                       and row.get('version_allocated')]
            if earlier:
                top = max(earlier, key=lambda row: parse_version(row_version(row)))
                if parse_version(manifest.get('version')) <= parse_version(row_version(top)):
                    problems.append('version %s did not grow past %s (sequence %d); every '
                                    'release bumps the minor number'
                                    % (manifest.get('version'), row_version(top), top.get('sequence')))
    return problems, manifest


def cmd_check(args):
    failed = 0
    for dist in args.dist:
        if not Path(dist).is_dir():
            continue                      # a glob over dist/ also matches BUILDS.json
        problems, manifest = problems_for(dist, Path(args.repo).resolve(), args.strict)
        if problems:
            failed = 1
            print('FAIL %s' % dist)
            for problem in problems:
                print('  - %s' % problem)
        else:
            print('ok   %s' % summary(manifest))
    return failed


# ------------------------------------------------------------------ backfill
# Provenance of the numbers already shipped in dist/. Every entry below states
# what the original manifest claimed and what is actually known about the build
# that produced it. Nothing here is re-measured; a claim without a build is
# marked `inherited` (or dropped to `none`) instead of being presented as this
# build's own number.
BACKFILL = {
    'c83eae8': {
        'apex_duels': dict(kind='declared',
                           claim='23/64 = 35.9% on local seed blocks 91001-91032, both sides, 0 faults',
                           measured_on=None,
                           note='declared with the joint-apex-late default on 2026-11-25; the build '
                                'that ran it was never recorded, so it is not evidence for this binary'),
        'snork_flood': dict(kind='declared',
                            claim='28/56 = 50.0% on the same blocks, 4 excluded because the rival did not answer',
                            measured_on=None,
                            note='same declared panel; build not recorded'),
        'latency_one_core': dict(kind='declared',
                                 claim='p99 181.5 ms, max 182.0 ms, zero responses >=500 ms over 4 cohorts x 1030 requests',
                                 measured_on=None,
                                 note='literal introduced on 2026-11-25 in 243a812; no bench report for this '
                                      'binary exists in artifacts/'),
    },
    '4eb613f': {
        'apex_duels': dict(kind='declared',
                           claim='23/64 = 35.9% on local seed blocks 91001-91032, both sides, 0 faults',
                           measured_on=None,
                           note='inherited from the 2026-11-25 declared panel; this commit changed no Rust source'),
        'snork_flood': dict(kind='declared',
                            claim='28/56 = 50.0% on the same blocks, 4 excluded because the rival did not answer',
                            measured_on=None,
                            note='same declared panel; build not recorded'),
        'latency_one_core': dict(kind='declared',
                                 claim='p99 181.5 ms, max 182.0 ms, zero responses >=500 ms over 4 cohorts x 1030 requests',
                                 measured_on=None,
                                 note='byte-identical binary to c83eae8 (no Rust source changed), so the same '
                                      'unrecorded bench is the only latency evidence'),
    },
    'f345625': {
        'apex_duels': dict(kind='declared',
                           claim='23/64 = 35.9% on local seed blocks 91001-91032, both sides, 0 faults',
                           measured_on=None,
                           note='inherited from the 2026-11-25 declared panel; not re-run for this binary'),
        'snork_flood': dict(kind='declared',
                            claim='28/56 = 50.0% on the same blocks, 4 excluded because the rival did not answer',
                            measured_on=None,
                            note='same declared panel; build not recorded'),
        'latency_one_core': dict(kind='declared',
                                 claim='p99 181.5 ms, max 182.0 ms, zero responses >=500 ms over 4 cohorts x 1030 requests',
                                 measured_on=None,
                                 note='copied literal; this build changed only the /start and /end handlers and '
                                      'no bench for it exists'),
    },
    'a2588bc': {
        'apex_duels': dict(kind='declared',
                           claim='23/64 = 35.9% on local seed blocks 91001-91032, both sides, 0 faults',
                           measured_on=None,
                           note='declared panel of the speed work; it predates this binary and does not apply to it'),
        'snork_flood': dict(kind='declared',
                            claim='28/56 = 50.0% on the same blocks, 4 excluded because the rival did not answer',
                            measured_on=None,
                            note='same declared panel; build not recorded'),
        'latency_one_core': dict(kind='bench',
                                 claim='p99 181.4 ms, max 181.4 ms, 0 responses >=500 ms, 0 timeout/invalid/transport over 8 cohorts',
                                 measured_on='a2588bc',
                                 source='artifacts/bench-speed-stacked.json',
                                 numbers={'p99_ms': 181.4, 'max_ms': 181.4, 'at_or_over_500_ms': 0,
                                          'faults': 0, 'cohorts': 8, 'requests': 240,
                                          'policy': 'joint-apex-late', 'bot_cpu': 0, 'driver_cpu': 2},
                                 note='replaces the copied 4-cohort literal: the archived report names this '
                                      'binary checksum. 6 of 8 cohorts are the duel fixture at ~180 ms, 2 answer '
                                      'in under 2 ms'),
    },
    '340dfc5': {
        'apex_duels': dict(kind='declared',
                           claim='23/64 = 35.9% on local seed blocks 91001-91032, both sides, 0 faults',
                           measured_on=None,
                           note='declared panel of the a2588bc speed work; not re-run for this or any later build'),
        'snork_flood': dict(kind='declared',
                            claim='28/56 = 50.0% on the same blocks, 4 excluded because the rival did not answer',
                            measured_on=None,
                            note='same declared panel; build not recorded'),
        'latency_one_core': dict(kind='bench',
                                 claim='p99 181.3 ms, max 182.1 ms, 0 responses >=500 ms, 0 timeout/invalid/transport over 8 cohorts of this binary',
                                 measured_on='340dfc5',
                                 numbers={'p99_ms': 181.3, 'max_ms': 182.1, 'at_or_over_500_ms': 0,
                                          'faults': 0, 'cohorts': 8, 'requests': None,
                                          'policy': 'joint-apex-late'},
                                 note='the bench ran on this binary, but its JSON lived in /tmp/release-bench.json '
                                      'and was deleted; the numbers survive only in this manifest'),
    },
}


def cmd_backfill(args):
    repo = Path(args.repo).resolve()
    ledger_path = Path(args.ledger)
    ledger = load_ledger(ledger_path)
    for dist in sorted(args.dist, key=lambda d: build_facts(repo, _commit_of(Path(d)))['number']):
        dist = Path(dist)
        path = dist / 'manifest.json'
        manifest = json.loads(path.read_text())
        old_build = manifest.get('build') or {}
        facts = build_facts(repo, old_build.get('commit') or manifest['commit'])
        short = facts['short']
        if manifest.get('schema') == SCHEMA:
            print('skip %s: already schema %d' % (dist.name, SCHEMA))
            continue
        plan = BACKFILL.get(short)
        if plan is None:
            raise SystemExit('%s: no backfill provenance recorded for %s; add it to BACKFILL '
                             'in tools/manifest.py instead of guessing' % (dist.name, short))
        measured = {name: measurement(build_short=short, source=entry.get('source'),
                                     numbers=entry.get('numbers'), **{k: v for k, v in entry.items()
                                                                     if k not in ('source', 'numbers')})
                    for name, entry in plan.items()}
        rebuilt = assemble(version=manifest['version'], facts=facts, policy=manifest['policy'],
                           binary=dist / 'snake-duels',
                           rustc=old_build.get('rustc') or 'not recorded',
                           target_cpu=old_build.get('target_cpu') or 'not recorded',
                           measured=measured, notes=manifest.get('notes') or [],
                           backfilled=True, built_at=old_build.get('built_at') or facts['committed_at'],
                           crate_version=manifest['version'],
                           version_source='backfilled; the old manifest carried this version')
        if rebuilt['binary_sha256'] != manifest['binary_sha256']:
            raise SystemExit('%s: binary checksum %s does not match the old manifest %s; '
                             'refusing to rewrite a package whose binary changed'
                             % (dist.name, rebuilt['binary_sha256'][:12], manifest['binary_sha256'][:12]))
        sequence = max([row['sequence'] for row in ledger['builds']] or [0]) + 1
        rebuilt['build']['sequence'] = sequence
        rebuilt['build']['built_at_source'] = 'commit time; the original build clock was not recorded'
        path.write_text(json.dumps(rebuilt, indent=2) + '\n')
        ledger['builds'].append(ledger_entry(rebuilt, sequence, backfilled=True))
        print(summary(rebuilt))
    save_ledger(ledger_path, ledger)
    return 0


def _commit_of(dist):
    return json.loads((dist / 'manifest.json').read_text()).get('commit') \
        or json.loads((dist / 'manifest.json').read_text())['build']['commit']


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--repo', default=str(ROOT))
    sub = parser.add_subparsers(dest='command', required=True)

    write = sub.add_parser('write', help='write manifest.json for a fresh package')
    write.add_argument('--dist', required=True)
    write.add_argument('--policy', required=True)
    write.add_argument('--commit', default='HEAD')
    write.add_argument('--version')
    write.add_argument('--bench')
    write.add_argument('--panel')
    write.add_argument('--panel-on')
    write.add_argument('--target-cpu', default=os.environ.get('SNAKE_TARGET_CPU', 'native'))
    write.add_argument('--ledger', default=str(ROOT / 'dist/BUILDS.json'))
    write.set_defaults(func=cmd_write)

    nxt = sub.add_parser('next-version', help='print the version the next package would get')
    nxt.add_argument('--ledger', default=str(ROOT / 'dist/BUILDS.json'))
    nxt.set_defaults(func=cmd_next_version)

    check = sub.add_parser('check', help='verify packages against this repository')
    check.add_argument('dist', nargs='+')
    check.add_argument('--strict', action='store_true', help='also require a ledger row')
    check.set_defaults(func=cmd_check)

    back = sub.add_parser('backfill', help='rewrite old-schema manifests with provenance')
    back.add_argument('dist', nargs='+')
    back.add_argument('--ledger', default=str(ROOT / 'dist/BUILDS.json'))
    back.set_defaults(func=cmd_backfill)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
