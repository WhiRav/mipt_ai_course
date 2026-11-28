#!/bin/sh
# Run the full local gate and print only the failures plus one summary line.
# The complete log stays in artifacts/check-<timestamp>.log for the rare case
# that a detail is needed; the log is read by hand.
set -u
cd -- "$(dirname -- "$0")/.."
mkdir -p artifacts
log="artifacts/check-$(date +%Y%m%d-%H%M%S).log"
if sh tools/check.sh >"$log" 2>&1
then
  tests=$(grep -cE '^test .* \.\.\. ok$' "$log" || true)
  printf 'gate OK: %s tests passed, log %s\n' "$tests" "$log"
else
  status=$?
  printf 'gate FAILED (status %s); first failures:\n' "$status"
  grep -nE '^(error|warning: unused)|FAIL |FAILED|panicked at|assertion|Traceback|Error:|not ok' "$log" | head -30
  printf 'full log: %s\n' "$log"
  exit "$status"
fi
