#!/usr/bin/env bash
# Usage: ./scripts/bench_report.sh [path-to-tkm] [--evidence new-directory]
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
if [[ $# == 0 || $1 == --evidence ]]; then
    set -- tkm "$@"
fi
# WindowsApps shims can be on PATH without a working interpreter.
for python_bin in python3 python; do
    if "$python_bin" -B -c 'import sys; sys.exit(sys.version_info < (3, 10))' >/dev/null 2>&1; then
        exec "$python_bin" -B "$script_dir/bench/report.py" "$@"
    fi
done
echo "Benchmark reports need Python 3.10 or newer." >&2
exit 1
