#!/usr/bin/env bash
# Three runs pinned to one core: stable, nightly (adds store_select), stable again.
set -u
cd "$(dirname "$0")"
export PATH="$HOME/.nix-profile/bin:$PATH"
CORE="${CORE:-2}"
rm -f run.done
taskset -c "$CORE" cargo bench --bench store -- --save-baseline stable1 > run-stable1.log 2>&1
taskset -c "$CORE" cargo +nightly bench --bench store --features nightly --target-dir target-nightly -- --save-baseline nightly1 > run-nightly1.log 2>&1
taskset -c "$CORE" cargo bench --bench store -- --save-baseline stable2 > run-stable2.log 2>&1
echo done > run.done
