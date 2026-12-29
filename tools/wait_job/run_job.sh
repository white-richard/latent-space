#!/usr/bin/env bash
# Run in the foreground so a supervisor sees the command's exit status.
if (( $# == 0 )); then
    echo 'usage: run_job.sh COMMAND [ARG ...]' >&2
    exit 2
fi

job=$(mktemp -d -- "${TMPDIR:-/tmp}/job.XXXXXXXXXX") || exit 1
printf '%s\n' "$job" || exit 1
(exec -- "$@") >"$job/log" 2>&1
rc=$?
printf '%s\n' "$rc" >"$job/status.tmp" && mv -- "$job/status.tmp" "$job/status" || exit 1
exit "$rc"
