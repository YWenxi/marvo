#!/usr/bin/env bash
# Stop the Solver sglang server launched by launch_solver.sh.

set -euo pipefail

PIDFILE=/tmp/visual_rzero_solver.pid
if [[ ! -f "$PIDFILE" ]]; then
  echo "stop_solver: no pidfile at $PIDFILE; nothing to do." >&2
  exit 0
fi

PID=$(cat "$PIDFILE")
if kill -0 "$PID" 2>/dev/null; then
  echo "stop_solver: killing pid=$PID"
  kill "$PID"
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    if ! kill -0 "$PID" 2>/dev/null; then break; fi
    sleep 1
  done
  if kill -0 "$PID" 2>/dev/null; then
    echo "stop_solver: SIGKILL pid=$PID"
    kill -9 "$PID"
  fi
else
  echo "stop_solver: pid=$PID not running"
fi
rm -f "$PIDFILE"
