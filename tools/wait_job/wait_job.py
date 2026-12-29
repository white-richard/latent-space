"""Wait quietly for one job. Run a trusted Python probe locally or over SSH."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def positive(value: str) -> int:
    number = int(value)
    if not 0 < number <= 31536000:
        raise argparse.ArgumentTypeError("expected 1 to 31536000 seconds")
    return number


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", help="SSH destination (default local)")
    parser.add_argument("--interval", type=positive, default=60)
    parser.add_argument("--probe-timeout", type=positive, default=30)
    parser.add_argument(
        "--outage", type=positive, default=300, help="seconds of failed observations"
    )
    parser.add_argument("--stall", type=positive, help="seconds without a changed progress token")
    parser.add_argument("--deadline", type=positive, help="maximum wait in seconds")
    parser.add_argument(
        "--disk",
        nargs=2,
        metavar=("PATH", "MIN_GIB"),
        help="alert while running if the worker filesystem has less space",
    )
    parser.add_argument("--once", action="store_true")
    parser.add_argument("probe", type=Path)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.host is not None and (
        not args.host or args.host.startswith("-") or any(c.isspace() for c in args.host)
    ):
        parser.error("invalid SSH destination")
    if args.disk:
        path, minimum = args.disk
        if not path or not minimum.isascii() or not minimum.isdecimal() or int(minimum) < 1:
            parser.error("--disk requires a path and a positive integer GiB threshold")
        args.disk = (path, int(minimum))
    return args


def command(args: argparse.Namespace) -> list[str]:
    if args.host is None:
        return [sys.executable, "-I", "-"]
    return [
        "ssh",
        "-T",
        "-oBatchMode=yes",
        "-oStrictHostKeyChecking=yes",
        "-oConnectionAttempts=1",
        "-oConnectTimeout=10",
        "-oClearAllForwardings=yes",
        args.host,
        f"timeout -k 2 {args.probe_timeout}s python3 -I -",
    ]


class Unavailable(Exception):
    pass


def observe(
    cmd: list[str], source: bytes, limit: float, disk: tuple[str, int] | None
) -> tuple[str, str]:
    with subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    ) as process:
        try:
            out, err = process.communicate(source, timeout=limit)
        except BaseException as exc:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            if isinstance(exc, subprocess.TimeoutExpired):
                raise Unavailable("probe timeout") from exc
            raise
        if process.returncode:
            message = f"exit {process.returncode}: {err[-500:].decode(errors='replace')}"
            if process.returncode in (255, 124, 137):
                raise Unavailable(message)
            raise ValueError(message)
    if disk:
        measurement, _, out = out.partition(b"\n")
    lines = out.decode().splitlines()
    if len(lines) != 1 or len(out) > 1024:
        raise ValueError("expected one short probe line")
    state, _, detail = lines[0].partition(" ")
    if state not in ("running", "done", "failed", "attention") or not detail.strip():
        raise ValueError(
            "expected running TOKEN, done MESSAGE, failed MESSAGE or attention MESSAGE"
        )
    if disk and state == "running":
        path, minimum = disk
        if not measurement.isdigit():
            raise ValueError(f"cannot measure disk at {path!r}: {measurement.decode()}")
        free = int(measurement)
        if free < minimum * 1024**3:
            return (
                "attention",
                f"low disk space at {path!r}: {free} bytes free, minimum {minimum} GiB",
            )
    return state, detail


def probe_source(args: argparse.Namespace) -> bytes:
    setup = f"import sys; sys.argv = {[str(args.probe), *args.args]!r}\n".encode()
    if args.disk:
        # Send one measurement line before the probe output in the same SSH call.
        # A terminal job result takes precedence over disk warnings and errors.
        path, _ = args.disk
        setup += f"""
import os, shutil
try:
    print(shutil.disk_usage(os.path.expanduser({path!r})).free, flush=True)
except OSError as error:
    print(repr(error), flush=True)
""".encode()
    return setup + args.probe.read_bytes()


def monitor(args: argparse.Namespace) -> int:
    start = time.monotonic()
    latest = None
    changed = start
    offline = None
    reason = ""

    def finish(event: str, detail: str, code: int) -> int:
        print(
            json.dumps(
                dict(
                    host=args.host or "local",
                    probe=str(args.probe),
                    event=event,
                    detail=detail,
                    progress=latest,
                    seconds=int(time.monotonic() - start),
                )
            ),
            flush=True,
        )
        return code

    try:
        source = probe_source(args)
        cmd = command(args)
        deadline = start + args.deadline if args.deadline else float("inf")
        while True:
            now = time.monotonic()
            if now >= deadline:
                return finish("deadline", "wait expired", 5)
            cutoff = deadline
            if offline is not None:
                if now >= offline + args.outage:
                    return finish("unavailable", reason, 3)
                cutoff = min(deadline, offline + args.outage)
            try:
                state, detail = observe(
                    cmd, source, min(args.probe_timeout, cutoff - now), args.disk
                )
            except Unavailable as exc:
                now = time.monotonic()
                if now >= deadline:
                    return finish("deadline", "wait expired during probe", 5)
                if offline is None:
                    offline = now
                reason = str(exc)
                wake = offline + args.outage
                if args.once or now >= wake:
                    return finish("unavailable", str(exc), 3)
            else:
                now = time.monotonic()
                offline = None
                if state != "running" or args.once:
                    return finish(
                        state, detail, {"done": 0, "failed": 1, "attention": 6, "running": 7}[state]
                    )
                if latest != detail:
                    latest, changed = detail, now
                wake = changed + args.stall if args.stall else deadline
                if args.stall and now >= wake:
                    return finish("stalled", "unchanged progress", 4)
            time.sleep(max(0, min(args.interval, wake - now, deadline - now)))
    except (ValueError, OSError) as exc:
        return finish("probe_error", str(exc), 2)


if __name__ == "__main__":

    def terminate(signum: int, frame: object) -> None:
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    sys.exit(monitor(arguments()))
