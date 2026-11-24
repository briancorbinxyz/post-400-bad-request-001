#!/usr/bin/env bash
# Repeats the groups that are sensitive to other load: five stable runs, three nightly.
set -u
cd "$(dirname "$0")"
export PATH="$HOME/.nix-profile/bin:$PATH"
CORE="${CORE:-2}"
rm -f repeat.done
for i in 1 2 3 4 5; do
  taskset -c "$CORE" cargo bench --bench store -- --save-baseline "rs$i" 'tail_mixed|decode' > "repeat-stable$i.log" 2>&1
done
for i in 1 2 3; do
  taskset -c "$CORE" cargo +nightly bench --bench store --features nightly --target-dir target-nightly -- --save-baseline "rn$i" 'tail_mixed|decode' > "repeat-nightly$i.log" 2>&1
done
echo done > repeat.done
