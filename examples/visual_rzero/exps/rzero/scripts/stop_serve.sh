#!/usr/bin/env bash
# Stop an sglang server launched by launch_serve.sh.
#
# Usage: stop_serve.sh PIDFILE

set -euo pipefail

PIDFILE=${1:?usage: stop_serve.sh PIDFILE}
if [[ ! -f "$PIDFILE" ]]; then
  echo "stop_serve: no pidfile at $PIDFILE; nothing to do." >&2
  exit 0
fi

PID=$(cat "$PIDFILE")
if kill -0 "$PID" 2>/dev/null; then
  echo "stop_serve: killing pid=$PID"
  kill "$PID"
  for _ in $(seq 1 10); do
    if ! kill -0 "$PID" 2>/dev/null; then break; fi
    sleep 1
  done
  if kill -0 "$PID" 2>/dev/null; then
    echo "stop_serve: SIGKILL pid=$PID"
    kill -9 "$PID"
  fi
else
  echo "stop_serve: pid=$PID not running"
fi
rm -f "$PIDFILE"
