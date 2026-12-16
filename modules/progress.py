"""Terminal progress helpers: stage markers, progress bars, print that keeps bars intact.

Uses tqdm when installed (the `datasets` package depends on it), otherwise prints a
line every ~10 s. When stderr is not a terminal (nohup, > log) bars refresh only every
30 s so log files stay readable, and bars marked tty_only are skipped.
"""

from __future__ import annotations

import sys
import time
from datetime import datetime

try:
    from tqdm import tqdm
except ImportError:  # fallback: plain lines
    tqdm = None

_T0 = time.time()


def interactive() -> bool:
    return sys.stderr.isatty()


def stage(i, n, msg):
    """Big marker for a pipeline stage: [i/n] message (clock, seconds since start)."""
    print(f"\n[{i}/{n}] {msg}   ({datetime.now():%H:%M:%S}, "
          f"{time.time() - _T0:.0f}s since start)", flush=True)


def say(msg=""):
    """print() that does not garble an active progress bar."""
    (tqdm.write if tqdm is not None else print)(str(msg))


class _Plain:
    def __init__(self, iterable, desc="", total=None, quiet=False):
        self.it, self.desc, self.quiet = iterable, desc, quiet
        if total is None:
            try:
                total = len(iterable)
            except TypeError:
                total = None
        self.total = total

    def __iter__(self):
        t0, last = time.time(), 0.0
        for i, x in enumerate(self.it, 1):
            yield x
            if self.quiet:
                continue
            now = time.time()
            if now - last > 10 or i == self.total:
                last = now
                eta = (f", ETA {(now - t0) / i * (self.total - i):.0f}s"
                       if self.total else "")
                print(f"  {self.desc}: {i}/{self.total or '?'}{eta}", flush=True)

    def set_postfix(self, *a, **k):
        pass

    def set_description(self, *a, **k):
        pass


def bar(iterable, desc="", total=None, tty_only=False, **kw):
    """Progress bar around any iterable. tty_only=True: show only in a terminal."""
    tty = interactive()
    if tqdm is None or (tty_only and not tty):
        return _Plain(iterable, desc, total, quiet=tty_only and not tty)
    kw.setdefault("mininterval", 0.5 if tty else 30.0)
    kw.setdefault("dynamic_ncols", True)
    kw.setdefault("ascii", not tty)
    return tqdm(iterable, desc=desc, total=total, **kw)
