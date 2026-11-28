#!/bin/sh
# Build the release the deployment runbook installs, and package it with a manifest.
#
# The gate runs first: a package that fails fmt, clippy, tests, the arm registry,
# the learning journal or the HTTP contract is not a release.
#
# The manifest is what makes a deployed bot identifiable later, so it is written
# by tools/manifest.py and never by hand: the release label carries the commit
# count and the short sha (`0.1.0+build.241.835afaa`), the source tree hash and
# the binary checksum pin the source and the file, and every measurement names
# the build it came from. A number from another binary stays visible as
# `measured_on: <other build>` instead of being copied into this package.
#
#   sh tools/package_release.sh                        # gate, build, smoke, package
#   sh tools/package_release.sh --bench                # also measure this binary
#   sh tools/package_release.sh --panel results.json   # attach a panel that ran here
#   POLICY=joint-apex-partial sh tools/package_release.sh
#
# The output is dist/snake-duels-<version>-<sha7>/ with the binary, its checksum
# and manifest.json. Nothing is uploaded and nothing is started on a server.
set -eu

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
POLICY=${POLICY:-joint-apex-late}
BENCH=0
PANEL=""
PANEL_ON=""
TARGET_CPU=${SNAKE_TARGET_CPU:-native}

while [ $# -gt 0 ]; do
    case "$1" in
        --bench) BENCH=1 ;;
        --panel) PANEL=${2:?--panel needs a file}; shift ;;
        --panel-on) PANEL_ON=${2:?--panel-on needs a commit short}; shift ;;
        --target-cpu) TARGET_CPU=$2; shift ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

# Pin the source before anything slow runs: a commit landing during the bench
# would otherwise name the directory after one build and the manifest after
# another. The same commit is used for the directory, the manifest and the check.
COMMIT=$(git rev-parse HEAD)
SHORT=$(git rev-parse --short=7 "$COMMIT")
# The release version steps one minor number per package; Cargo.toml is only a
# floor. tools/manifest.py owns both the number and its ledger entry.
VERSION=$(python3 tools/manifest.py next-version)
if [ "$(git status --porcelain | wc -l | tr -d ' ')" != "0" ]; then
    echo "refusing to package a dirty tree: commit or stash first" >&2
    exit 1
fi
echo "== source $SHORT ($(git show -s --format=%s "$COMMIT")), release version $VERSION"

echo "== gate"
sh tools/check.sh

echo "== build"
cargo build --release --locked

echo "== HTTP contract and CLI duel"
python3 tools/smoke_bot.py

BENCH_JSON="artifacts/release-bench-$SHORT.json"
if [ "$BENCH" = "1" ]; then
    echo "== one-core latency bench"
    rm -f "$BENCH_JSON"
    python3 tools/bench_move.py --bot-cpu 2 --driver-cpu 0 --policy "$POLICY" --output "$BENCH_JSON"
fi

echo "== package"
if [ "$(git rev-parse HEAD)" != "$COMMIT" ]; then
    echo "HEAD moved from $SHORT to $(git rev-parse --short=7 HEAD) while the build ran;" >&2
    echo "the binary and the source no longer match. Re-run the packaging." >&2
    exit 1
fi
if [ "$(git status --porcelain | wc -l | tr -d ' ')" != "0" ]; then
    echo "refusing to package a dirty tree: commit or stash first" >&2
    exit 1
fi
DIST="dist/snake-duels-$VERSION-$SHORT"
rm -rf "$DIST"
mkdir -p "$DIST"
cp target/release/snake-duels "$DIST/snake-duels"
chmod 755 "$DIST/snake-duels"

set -- write --dist "$DIST" --policy "$POLICY" --commit "$COMMIT" --version "$VERSION" \
    --target-cpu "$TARGET_CPU"
if [ "$BENCH" = "1" ]; then set -- "$@" --bench "$BENCH_JSON"; fi
if [ -n "$PANEL" ]; then
    set -- "$@" --panel "$PANEL"
    [ -z "$PANEL_ON" ] || set -- "$@" --panel-on "$PANEL_ON"
fi
python3 tools/manifest.py "$@"

echo "== verify package"
python3 tools/manifest.py check "$DIST" --strict

echo "package: $DIST"
cat "$DIST/manifest.json"
