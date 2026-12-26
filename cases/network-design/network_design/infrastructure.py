"""The runner's infrastructure: JSON files, code digest, log, free memory, process pool. It decides no number, so it is not in the
freshness keys."""

from __future__ import annotations

import ast
import ctypes
import functools
import hashlib
import importlib
import inspect
import json
import math
import multiprocessing
import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

GB = 2**30

# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------


def clean(x):
    """What JSON can hold: numpy types to Python's, NaN and infinity to `None`, tuples to lists."""
    if isinstance(x, Mapping):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    return None if isinstance(x, float) and not math.isfinite(x) else x


def put_in_place(temporary: Path, target: Path) -> None:
    """`os.replace`; if another program holds the file at that moment, waits a little and tries again."""
    for wait in (0.1, 0.5, 2, 5, None):
        try:
            return os.replace(temporary, target)
        except PermissionError:
            if wait is None:
                raise
            time.sleep(wait)


def temporary_path(target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    return target.with_name(f"{target.name}.{os.getpid()}.tmp")


def write_json(d: Mapping, target: Path) -> None:
    """Writes under a temporary name and puts it in place: no half file is left."""
    temporary = temporary_path(target)
    temporary.write_text(json.dumps(clean(d), ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    put_in_place(temporary, target)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Code digest
# ---------------------------------------------------------------------------


def source(module) -> str:
    """The module's source text."""
    return Path(inspect.getsourcefile(module)).read_text(encoding="utf-8")


@functools.lru_cache(maxsize=None)
def _code(text: str) -> str:
    """The tree of the code; comments and docstrings are not in it, a corrected spelling does not make hours of runs stale."""
    tree = ast.parse(text)
    for d in ast.walk(tree):
        if isinstance(d, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and ast.get_docstring(d, False) is not None:
            d.body = d.body[1:]
    return ast.dump(tree)


def digest(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:12]


def code_digest(package: str, names: Sequence[str]) -> str:
    return digest(*(_code(source(importlib.import_module(f"{package}.{name}"))) for name in names))


# ---------------------------------------------------------------------------
# Log and memory
# ---------------------------------------------------------------------------


class Log:
    def __init__(self, file: Path):
        self.file = file
        file.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, text: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
        print(line, flush=True)
        with open(self.file, "a", encoding="utf-8") as f:
            f.write(line + "\n")


class _Status(ctypes.Structure):
    _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong),
                *((name, ctypes.c_ulonglong) for name in ("physical", "free_physical", "page", "free_page", "virtual", "free_virtual", "extended"))]


class _Memory(ctypes.Structure):
    _fields_ = [("size", ctypes.c_ulong), ("page_faults", ctypes.c_ulong),
                *((name, ctypes.c_size_t) for name in ("peak", "now", "a", "b", "c", "d", "reserved", "reserved_peak"))]


def free_memory_gb() -> float:
    """Usable memory: the smaller of the free physical memory and the memory that can still be reserved."""
    if os.name != "nt":
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / GB
    d = _Status()
    d.size = ctypes.sizeof(d)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(d))
    return min(d.free_physical, d.free_page) / GB


def peak_memory_gb() -> float:
    """The peak working set of the process."""
    if os.name != "nt":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    k32, psapi, b = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi"), _Memory()
    b.size, k32.GetCurrentProcess.restype = ctypes.sizeof(b), ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Memory), ctypes.c_ulong]
    return b.peak / GB if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(b), b.size) else float("nan")


# ---------------------------------------------------------------------------
# Process pool
# ---------------------------------------------------------------------------


def _close_with_parent() -> None:
    """The start of a worker: if the main process dies the worker closes at once and does not sit on memory."""
    def wait():
        multiprocessing.parent_process().join()
        os._exit(1)
    threading.Thread(target=wait, daemon=True).start()


def _worker(function: Callable, *arguments) -> tuple[float, float]:
    start = time.perf_counter()
    function(*arguments)
    return time.perf_counter() - start, peak_memory_gb()


def in_pool(block: str, jobs: Sequence[tuple[str, Callable, tuple]], workers: int, log: Callable[[str], None]) -> None:
    """Hands out the jobs (name, function, arguments) in order; the jobs write their results to their own files. With `workers` 0 it
    runs in this process (tests). If a job fails, the running ones are killed and the error goes up. It writes to the log at most
    once a minute."""
    start, done, peak, last = time.time(), 0, 0.0, 0.0

    def finished(name: str, result: tuple[float, float]) -> None:
        nonlocal done, peak, last
        done, peak = done + 1, max(peak, result[1])
        if time.time() - last >= 60 or done == len(jobs):
            last, passed = time.time(), (time.time() - start) / 60
            log(f"[{block}] {done}/{len(jobs)} {name}: {result[0]:.0f} s; {passed:.1f} min passed, "
                f"~{passed * (len(jobs) / done - 1):.0f} min left; peak memory of a worker {peak:.1f} GB")

    if workers < 1:
        for name, function, arguments in jobs:
            finished(name, _worker(function, *arguments))
        return
    h = ProcessPoolExecutor(max_workers=min(workers, len(jobs)), initializer=_close_with_parent)
    try:
        future = {h.submit(_worker, function, *arguments): name for name, function, arguments in jobs}
        for f in as_completed(future):
            finished(future[f], f.result())
    except BaseException:
        for p in list((h._processes or {}).values()):  # only this pool's workers
            p.terminate()
        h.shutdown(wait=False, cancel_futures=True)
        raise
    h.shutdown()
