#!/bin/sh
# The local gate: formatting, lints, tests, release build, arm registry, HTTP contract.
#
# This is the trimmed form of the gate the project ran while the bot was being
# developed: the search-arm registry check stays because a forgotten arm in
# `Plan::from_policy` or `space::bonus` silently plays a different policy, and
# the HTTP contract stays because a refusal on `/move` costs a game.
#
#   sh tools/check.sh
set -eu
cd -- "$(dirname -- "$0")/.."
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
cargo build --release --locked
python3 tools/check_arms.py
python3 tools/smoke_bot.py
# A release script that does not parse is worse than one that fails loudly.
for script in tools/*.sh; do
    case "$(head -1 "$script")" in
        *bash*) bash -n "$script" ;;
        *) sh -n "$script" ;;
    esac
done
