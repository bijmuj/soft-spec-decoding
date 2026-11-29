#!/bin/bash
# Runs the commands in queue.txt (repository root) one at a time, oldest first.
#
# Each command is removed from the file just before it starts, so the queue can be edited while a job runs:
# append, reorder or delete the lines that are still waiting. Edit by writing a new file and renaming it over
# queue.txt (never truncate it in place). Blank lines and lines starting with # are skipped. A line that waits,
# for example `while [ -f HOLD ]; do sleep 30; done`, pauses the queue until the file HOLD is removed.
#
# Start it in the background from the repository root:
#     nohup bash tools/run_queue.sh >> logs/queue.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
queue=queue.txt
while [ -s "$queue" ]; do
  command=$(head -n 1 "$queue")
  tail -n +2 "$queue" > "$queue.tmp" && mv "$queue.tmp" "$queue"
  case "$command" in \#*|"") continue;; esac
  echo "$(date '+%d %b %H:%M') start: $command"
  bash -c "$command"
  echo "$(date '+%d %b %H:%M') exit $?: $command"
done
echo "$(date '+%d %b %H:%M') queue empty"
