#!/usr/bin/env bash
# Run the local quality gates used by CI.
#
#   ./scripts/check.sh
#
# The script is intentionally dependency-light: shell and man checks are
# skipped when the corresponding tool is not installed.
set -euo pipefail

cd "$(dirname "$0")/.."

echo "== ruff"
ruff check .

echo "== pytest"
pytest -q

echo "== shell syntax"
bash -n scripts/check.sh
bash -n completions/delos-train.bash

if command -v shellcheck >/dev/null 2>&1; then
    echo "== shellcheck"
    shellcheck scripts/check.sh completions/delos-train.bash
else
    echo "== shellcheck (not installed, skipped)"
fi

if command -v zsh >/dev/null 2>&1; then
    echo "== zsh syntax"
    zsh -n completions/_delos-train
else
    echo "== zsh (not installed, skipped)"
fi

if command -v fish >/dev/null 2>&1; then
    echo "== fish syntax"
    fish --no-execute completions/delos-train.fish
else
    echo "== fish (not installed, skipped)"
fi

if command -v groff >/dev/null 2>&1; then
    echo "== man page"
    groff -man -z man/delos-train.1
else
    echo "== groff (not installed, skipped)"
fi

echo "all checks passed"
