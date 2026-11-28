"""Check that every search arm is wired into every hand-written place.

Three failure modes are covered:

* a policy name in the binary's dispatch table that is missing from (or extra
  in) the error text, the strong-panel config, or a tool's own list;
* an `Experiment` variant that no `Plan::from_policy` arm matches, which makes
  an unknown arm fall through to another plan;
* an `Experiment` variant that no `space::bonus` arm matches and that is not in
  the declared list of arms sharing the plain territory term, which silently
  switches the evaluation of the whole arm.

Runs in `tools/check_m1.sh`. Exit status 1 lists every problem it found.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from arms import DEFAULT_POLICY, ERROR_LIST, LEGACY, POLICIES, ROOT

# Variants that deliberately have no own arm in `space::bonus`: they take the
# inner fallback (the frozen unbounded territory term) or no positional term at
# all. Add a variant here only with a test that shows that is what it means.
INNER_FALLBACK = frozenset({
    'D4Voronoi', 'D5Voronoi', 'FoodVoronoi', 'D5FoodVoronoi', 'DeepVoronoi',
    'DeepFoodVoronoi', 'MoveOrderVoronoi', 'MoveOrderFoodVoronoi', 'KillerVoronoi',
    'KillerDeepVoronoi', 'KillerD8RawVoronoi',
})
NO_BONUS = frozenset({'D3', 'D4', 'D4Ordered', 'Forced1'})

# Variants whose positional term is written as their own arm of the *outer*
# match: they either return early (FoodRace/FoodExit have no positional term on
# purpose) or use the array ETAs directly (Escape, Choke, Territory). The inner
# match is reached only by the Voronoi family, so these never appear there.
OWN_OUTER_ARM = frozenset({'Escape', 'Choke', 'Territory', 'FoodRace', 'FoodExit'})

# Variants that replace the leaf evaluation outright instead of adding a term
# to it, so they never reach `space::bonus`. `search::leaf` names them.
LEAF_OVERRIDE = frozenset(
    {
        'ApexVoronoi',
        'ApexLate165',
        'ApexLate150',
        'ApexSlack',
        'ApexMob',
        'ApexLate',
        'ApexNarrow',
        'ApexFast',
        'ApexPress',
        'ApexTime',
        'ApexPartial',
        'ApexContact',
    }
)

# Tools shipped with this copy that read the arm list from `arms.py`.
IMPORTERS = ('bench_move.py',)
ENUM = re.compile(r'pub enum Experiment \{(?P<body>.*?)\n\}', re.S)
VARIANT = re.compile(r'^\s+(?P<name>[A-Z]\w+),?', re.M)
ARM_USE = re.compile(r'Experiment::(?P<name>\w+)')


def body_of(text, marker):
    """Return the braced body of the function or item that starts at `marker`."""
    start = text.index(marker)
    opening = text.index('{', start)
    depth = 0
    for offset in range(opening, len(text)):
        if text[offset] == '{':
            depth += 1
        elif text[offset] == '}':
            depth -= 1
            if depth == 0:
                return text[opening:offset + 1]
    raise ValueError(f'unbalanced braces after {marker}')


def variants():
    body = ENUM.search((ROOT / 'src/strategy.rs').read_text())
    if body is None:
        raise ValueError('no Experiment enum in strategy.rs')
    return tuple(VARIANT.findall(body.group('body')))


def inner_match(text):
    """Return the body of the second `match mode {` in `bonus`.

    `bonus` first groups arms by evaluator family and then picks the term inside
    the group. A variant listed only in the outer group still falls through the
    inner fallback, which is the silent-wiring failure this check exists for.
    """
    first = text.index('match mode {')
    second = text.index('match mode {', first + 1)
    opening = text.index('{', second)
    depth = 0
    for offset in range(opening, len(text)):
        if text[offset] == '{':
            depth += 1
        elif text[offset] == '}':
            depth -= 1
            if depth == 0:
                return text[opening:offset + 1]
    raise ValueError('unbalanced inner match in bonus')


def used_arms_text(text, marker):
    return set(ARM_USE.findall(body_of(text, marker)))


def used_arms(path, marker):
    return used_arms_text((ROOT / path).read_text(), marker)


def problems():
    found = []
    arms = set(POLICIES)
    if len(arms) != len(POLICIES):
        found.append(f'duplicate arm in main.rs: {len(POLICIES)} names, {len(arms)} unique')
    if set(ERROR_LIST) != arms:
        found.append('main.rs error text lists '
                     f'missing={sorted(arms - set(ERROR_LIST))} extra={sorted(set(ERROR_LIST) - arms)}')
    if DEFAULT_POLICY not in arms:
        found.append(f'default arm {DEFAULT_POLICY} is not in the dispatch table')

    config = json.loads((ROOT / 'config/strong-dev.json').read_text())
    configured = config['policies']
    if len(set(configured)) != len(configured):
        found.append('duplicate arm in config/strong-dev.json')
    if set(configured) - arms:
        found.append(f'config/strong-dev.json has unregistered arms {sorted(set(configured) - arms)}')
    uncovered = arms - set(configured) - set(LEGACY)
    if uncovered:
        found.append(f'config/strong-dev.json misses registered arms {sorted(uncovered)}; '
                     f'either add them or declare them in tools/arms.py LEGACY')
    if not config.get('seeds') or len(set(config['seeds'])) != len(config['seeds']):
        found.append('config/strong-dev.json needs unique seeds')
    if not config.get('profiles') or len(set(config['profiles'])) != len(config['profiles']):
        found.append('config/strong-dev.json needs unique profiles')

    for name in IMPORTERS:
        path = ROOT / 'tools' / name
        if 'from arms import' not in path.read_text():
            found.append(f'tools/{name} keeps its own arm list; import it from tools/arms.py')

    wired = set(variants())
    planned = used_arms('src/strategy/search.rs', 'fn from_policy')
    if wired - planned:
        found.append(f'Plan::from_policy does not match {sorted(wired - planned)}; '
                     'the arm silently uses another plan')
    bonus_text = body_of((ROOT / 'src/strategy/space.rs').read_text(), 'pub(super) fn bonus')
    inner = inner_match(bonus_text)
    scored = (set(ARM_USE.findall(inner)) | INNER_FALLBACK | NO_BONUS | OWN_OUTER_ARM
              | LEAF_OVERRIDE)
    silent = wired - scored
    if silent:
        found.append(f'space::bonus does not score {sorted(silent)} specifically and they are not '
                     'declared as using the shared term; the arm silently evaluates differently')
    mentioned = used_arms('src/strategy/space.rs', 'pub(super) fn bonus')
    if mentioned - wired:
        found.append(f'space::bonus mentions unknown variants {sorted(mentioned - wired)}')
    # A declaration in the check must name a real variant, otherwise the
    # exemption outlives the arm it was written for.
    declared = INNER_FALLBACK | NO_BONUS | OWN_OUTER_ARM | LEAF_OVERRIDE
    if declared - wired:
        found.append(f'tools/check_arms.py declares unknown variants {sorted(declared - wired)}')
    leaf_text = (ROOT / 'src/strategy/search.rs').read_text()
    if LEAF_OVERRIDE - set(ARM_USE.findall(leaf_text)):
        found.append(f'tools/check_arms.py declares {sorted(LEAF_OVERRIDE)} as leaf overrides, '
                     'but search.rs never names them')
    if OWN_OUTER_ARM - mentioned:
        found.append(f'tools/check_arms.py declares {sorted(OWN_OUTER_ARM - mentioned)} as having '
                     'their own arm, but space::bonus never names them')
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', action='store_true', help='print the registry instead of a report')
    args = parser.parse_args()
    found = problems()
    if args.json:
        print(json.dumps({'default': DEFAULT_POLICY, 'legacy': list(LEGACY),
                          'policies': list(POLICIES), 'variants': list(variants()),
                          'problems': found}, indent=2))
        return int(bool(found))
    for problem in found:
        print(f'FAIL {problem}')
    if found:
        print(f'arms: {len(POLICIES)} registered, {len(found)} problem(s)')
        return 1
    print(f'arms OK: {len(POLICIES)} policies (default {DEFAULT_POLICY}, legacy {", ".join(LEGACY)}), '
          f'{len(variants())} variants wired into the plan and the evaluation')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
