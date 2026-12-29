import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parent.resolve()


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])

    def invoke(*args):
        result = subprocess.run(
            [sys.executable, HERE / "wait_job.py", *args], capture_output=True, text=True, timeout=8
        )
        assert not result.stderr
        event = json.loads(result.stdout)
        return result.returncode, event["event"], event["detail"]

    return invoke


def executable(name, body):
    path = Path(name)
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o700)


def test_ssh_recovery_and_quoting(run):
    executable(
        "ssh",
        '''if ! test -e first; then touch first; exit 255; fi
for last do :; done
exec sh -c "$last"''',
    )
    Path("probe").write_text('print("done",sys.argv[1])')
    arg = "a b; $(exit 1) '"
    assert run("--host", "test", "--interval", "1", "probe", arg) == (0, "done", arg)


def test_outage(run):
    executable("ssh", "exit 255")
    assert run("--host", "test", "--outage", "1", HERE / "exit_file.py", "status")[:2] == (
        3,
        "unavailable",
    )


@pytest.mark.parametrize(
    "program",
    [
        "print('done ok');raise SystemExit(1)",
        "print('done ok\\nbanner')",
        "print('done')",
        "print('unexpected ok')",
        "",
    ],
)
def test_fail_closed(run, program):
    Path("probe").write_text(program)
    assert run("--once", "probe")[:2] == (2, "probe_error")


def test_timeout(run):
    Path("probe").write_text("import time; time.sleep(30)")
    assert run("--probe-timeout", "1", "--once", "probe")[:2] == (3, "unavailable")
    assert run("--deadline", "1", "probe")[:2] == (5, "deadline")


def test_marker(run):
    args = [HERE / "exit_file.py", "status", "log"]
    assert run("--stall", "1", *args)[:2] == (4, "stalled")
    for code, event in [("0", (0, "done")), ("137", (1, "failed")), ("bad", (2, "probe_error"))]:
        Path("status").write_text(code)
        assert run("--once", *args)[:2] == event


def test_progress(run):
    Path("probe").write_text("""from pathlib import Path
p=Path('tick')
n=int(p.read_text()) if p.exists() else 0
p.write_text(str(n+1))
print('running' if n<2 else 'done',n)""")
    assert run("--interval", "1", "--stall", "1", "probe") == (0, "done", "2")


def test_running_marker(run):
    Path("progress").write_bytes(b"work")
    assert run("--once", HERE / "exit_file.py", "status", "progress") == (7, "running", "4")


def test_external_probe_attention(run):
    probe = Path("project/check.py")
    probe.parent.mkdir()
    probe.write_text("print('attention low disk space')")
    assert run("--once", probe) == (6, "attention", "low disk space")


@pytest.mark.parametrize("code", [0, 23])
def test_launch(run, tmp_path, monkeypatch, code):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    arg = "two words; $HOME"
    result = subprocess.run(
        [
            "bash",
            HERE / "run_job.sh",
            sys.executable,
            "-c",
            "import sys; print(sys.argv[1]); print('err', file=sys.stderr); sys.exit(int(sys.argv[2]))",
            arg,
            str(code),
        ],
        capture_output=True,
        text=True,
        timeout=5,
    )
    job = Path(result.stdout.strip())
    assert result.returncode == code
    assert set((job / "log").read_text().splitlines()) == {arg, "err"}
    assert not (job / "status.tmp").exists()
    assert run("--once", HERE / "exit_file.py", job / "status") == (
        int(code != 0),
        "failed" if code else "done",
        f"exit {code}",
    )


def test_missing_command(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    result = subprocess.run(
        ["bash", HERE / "run_job.sh", "./no-such-command"],
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 127
    assert (Path(result.stdout.strip()) / "status").read_text().strip() == "127"


def test_killed_launcher(tmp_path, monkeypatch, run):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    result = subprocess.run(
        ["bash", HERE / "run_job.sh", "sh", "-c", "kill -KILL $PPID"],
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == -9
    job = Path(result.stdout.strip())
    assert not (job / "status").exists()
    assert run("--deadline", "1", HERE / "exit_file.py", job / "status")[:2] == (5, "deadline")


def test_disk_on_worker(run):
    executable(
        "ssh",
        """for last do :; done
cd worker || exit 1
exec sh -c "$last" """,
    )
    Path("worker/data space").mkdir(parents=True)
    args = [
        "--host",
        "worker",
        "--once",
        "--disk",
        "data space",
        "999999999",
        HERE / "exit_file.py",
        "status",
    ]
    assert run(*args)[:2] == (6, "attention")
    for code, event in [("0", (0, "done")), ("9", (1, "failed"))]:
        Path("worker/status").write_text(code)
        assert run(*args)[:2] == event


def test_disk_missing(run):
    assert run("--once", "--disk", "missing", "1", HERE / "exit_file.py", "status")[:2] == (
        2,
        "probe_error",
    )
