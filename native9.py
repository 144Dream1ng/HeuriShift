"""Native H2 A* for 6x6 boards. Build locally with python native9.py."""
import ctypes as ct
from functools import lru_cache
from operator import index
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

from solvers import Result

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT/"rush9.c"
LIB = ROOT/"scratch"/"native9"/("rush9.dll" if sys.platform=="win32" else "rush9.so")
I, U = ct.c_uint32, ct.c_uint64


def available():
    return LIB.is_file() and LIB.stat().st_mtime_ns >= SOURCE.stat().st_mtime_ns


@lru_cache(maxsize=1)
def load():
    if not available():
        raise RuntimeError("Build with python native9.py")
    fn = ct.CDLL(str(LIB)).rush9
    fn.argtypes = [ct.c_int, ct.POINTER(I), U, ct.c_int, ct.POINTER(U), I, ct.POINTER(I)]
    fn.restype = ct.c_int
    return fn


def search(board, start, mode="bucket"):
    begin = perf_counter_ns()
    start = index(start)
    if board.n != 6 or not 0 <= start < board.size or mode not in ("heap","bucket"):
        raise ValueError("invalid board, key or mode")
    n = len(board.cars)
    if not 1 <= n <= 18 or any(c.axis not in ("H","V") or not 0 <= c.lane < 6
                               or c.length not in (2,3) for c in board.cars):
        raise ValueError("unsupported geometry")
    spec = (I*(3*n))(*(v for c in board.cars for v in (c.axis=="V",c.lane,c.length)))
    stats = (I*2)()
    size = 128
    while True:
        path = (U*size)()
        count = load()(n,spec,start,mode=="bucket",path,size,stats)
        if count != -2:
            break
        size *= 2
    if count == -3:
        raise ValueError("invalid or overlapping vehicles")
    if count < 0:
        raise MemoryError("native search capacity exceeded")
    result = Result(path=tuple(path[:count]),expanded=stats[0],calls=stats[1],iterations=1)
    result.total_ns = perf_counter_ns()-begin
    return result


if __name__ == "__main__":
    LIB.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run([sys.executable,"-m","ziglang","cc","-std=c11","-O3","-Wall","-Wextra",
                    "-shared",SOURCE,"-o",LIB],check=True)
    print(LIB)
