# Wait for a job

Run the helper **on the worker** with a foreground command. It prints a fresh private directory, captures stdout and stderr in `log`, atomically writes the exit code to `status`, and returns that code. Set `TMPDIR` to an existing absolute directory on persistent storage if the default temporary directory may be cleared.

```bash
./run_job.sh python3 train.py
```

From this directory on the observing machine, substitute the printed directory and worker name. Omit `--host worker` for local jobs. The disk path should be on the filesystem that holds the outputs.

```bash
python3 wait_job.py --host worker --disk /data 20 --stall 3600 --deadline 39600 \
  exit_file.py /tmp/job.EXAMPLE/status /tmp/job.EXAMPLE/log
```

Use one background command in a runner that wakes the agent on completion. The watcher stays quiet until it prints one JSON result and exits. Try `--once` first. A shell alone cannot wake an idle agent. Loss of the observing machine or session can silence the watcher. Starting another wait resets its timers.

| Event | Exit | Meaning |
| --- | --- | --- |
| done | 0 | The wrapped command exited zero. Verify artifacts separately. |
| failed | 1 | The command returned a nonzero exit code. |
| probe_error | 2 | Invalid output, inaccessible disk path or probe error |
| unavailable | 3 | SSH failure or timeout beyond the outage allowance |
| stalled | 4 | Unchanged progress |
| deadline | 5 | Wait budget expired. Check the job before starting another wait. |
| attention | 6 | Low disk or a custom probe warning |
| running | 7 | Still running with `--once` |

## Operating notes

- Use Python 3.9+ on Linux. Remote checks require trusted noninteractive SSH, Python 3 and GNU timeout. The local probe travels over stdin. Only the launch helper needs to be present on the worker for a wrapped job.
- To use a transient service, run `systemd-run --user --working-directory="$PWD" "$PWD/run_job.sh" /absolute/path/to/command` and read the printed directory in the unit journal. The marker survives unit unloading. Wrap an entire script to cover multiple stages and their verification. Make the script propagate failures.
- A killed wrapper can leave no marker. Keep a deadline below the runner's timeout. The example allows 11 hours. For a silent job omit the log argument and `--stall`. Otherwise choose a stall threshold above the longest quiet phase. Log growth can hide a loop.
- All times are positive integer seconds. Poll immediately and then every `--interval` (60 by default). Each check has a `--probe-timeout` of 30. Probe exits 255, 124 and 137 count as unavailable. Retry for `--outage` (300) after the first failure. Keep the interval shorter than the outage allowance. A good check clears the outage. Power loss and network failure can look alike.
- Optional `--disk PATH MIN_GIB` checks available bytes on the worker against a positive whole GiB threshold. Only running jobs trigger disk alerts. The watcher never stops or retries the job.

## Custom probes

Keep project logic in its own repository. Replace `exit_file.py` and its arguments with a trusted local Python script and its arguments. Watcher options go first. Use absolute paths or paths relative to the worker's login directory over SSH.

Print one UTF-8 line up to 1024 bytes and exit zero. Use `running TOKEN` with a changing work counter, `done MESSAGE`, `failed MESSAGE` or `attention MESSAGE`. Keep both streams small and free of secrets. A missing process alone cannot prove success.

Run tests with `python -m pytest -q test_wait.py`.
