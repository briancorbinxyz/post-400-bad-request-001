#!/usr/bin/env bash
cd "$(dirname "$0")"
setsid nohup "./${1:-run-all.sh}" > /dev/null 2>&1 < /dev/null &
