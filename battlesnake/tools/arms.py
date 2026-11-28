"""The search-arm registry, read from the binary's own dispatch table.

`main.rs` is the only place that has to know every policy name: a name that is
missing there cannot be selected at runtime. Tools import this module instead
of keeping parallel copies of the list, so adding an arm cannot leave one tool
behind. `tools/check_arms.py` checks the remaining hand-written places
(`config/strong-dev.json`, the `Experiment` wiring) and runs in `check_m1.sh`.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAIN = ROOT / 'src' / 'main.rs'

# Baselines kept out of the default strong-panel run: they answer through
# non-search policies and are compared on the older ladders.
LEGACY = ('m1', 'pos-v1', 'eval-v2')

_DISPATCH = re.compile(r'match env::var\("SNAKE_POLICY"\)(?P<body>.*?)\n    \};', re.S)
_ARM = re.compile(r'^\s+"(?P<name>[a-z0-9-]+)" =>', re.M)
_ERROR = re.compile(r'unknown SNAKE_POLICY \((?P<list>[^)]*)\)')
_DEFAULT = re.compile(r'env::var\("SNAKE_POLICY"\)[\s\S]*?unwrap_or\("(?P<name>[^"]+)"\)')


def parse(text):
    """Return (arms in dispatch order, default arm, arms named in the error text)."""
    dispatch = _DISPATCH.search(text)
    if dispatch is None:
        raise ValueError('no SNAKE_POLICY dispatch table in main.rs')
    arms = _ARM.findall(dispatch.group('body'))
    error = _ERROR.search(text)
    default = _DEFAULT.search(text)
    if not arms or error is None or default is None:
        raise ValueError('incomplete SNAKE_POLICY dispatch table in main.rs')
    return tuple(arms), default.group('name'), tuple(name.strip() for name in error.group('list').split(','))


POLICIES, DEFAULT_POLICY, ERROR_LIST = parse(MAIN.read_text())
