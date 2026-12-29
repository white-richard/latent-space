"""Observe an atomic exit-code file and an optional progress file."""

import sys
from pathlib import Path

marker, *progress = map(lambda name: Path(name).expanduser(), sys.argv[1:])
try:
    code = marker.read_text().strip()
except FileNotFoundError:
    if progress:
        (path,) = progress
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            size = 0
        print("running", size)
    else:
        print("running pending")
else:
    if not code.isascii() or not code.isdecimal() or not 0 <= int(code) <= 255:
        raise ValueError("invalid exit status")
    print("done" if int(code) == 0 else "failed", "exit", code)
