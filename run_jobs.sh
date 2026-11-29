#!/bin/bash
# Job-list runner: takes the first line of queue_jobs.txt, removes it, runs it. Pending jobs can be edited safely.
cd "$(dirname "$0")"
J=queue_jobs.txt
while [ -s $J ]; do
  cmd=$(head -n 1 $J); tail -n +2 $J > $J.tmp && mv $J.tmp $J
  case "$cmd" in \#*|"") continue;; esac
  echo "$(date '+%d %b %H:%M') start: $cmd"
  bash -c "$cmd"
  echo "$(date '+%d %b %H:%M') exit $?: $cmd"
done
echo "queue done $(date)"
