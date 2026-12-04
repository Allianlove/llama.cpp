"""Memory-bandwidth scaling microbenchmark.

Measures effective DRAM bandwidth (GB/s) for read-only streaming and
read+write streaming kernels while scaling the worker-thread count.
Buffer size is deliberately far larger than LLC so the kernel is
memory-bound rather than cache-bound.
"""
import csv
import os
import sys
import threading
import time

import numpy as np

BUFFER_MB = 512                      # total bytes touched per kernel call
THREADS = [1, 2, 4, 6, 8, 12, 14, 20]
REPS = 5                             # best-of-N, keeps the max sustained rate
N = (BUFFER_MB * 1024 * 1024) // 4   # float32 elements
F32 = 4


def _run_threaded(kernel, nthreads, n_elems):
    chunk = n_elems // nthreads
    bounds = []
    for i in range(nthreads):
        lo = i * chunk
        hi = n_elems if i == nthreads - 1 else (i + 1) * chunk
        bounds.append((lo, hi))
    barrier = threading.Barrier(nthreads)

    def worker(lo, hi):
        barrier.wait()
        kernel(lo, hi)

    ts = [threading.Thread(target=worker, args=b) for b in bounds]
    t0 = time.perf_counter()
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return time.perf_counter() - t0


def main():
    src = np.ones(N, dtype=np.float32)
    dst = np.empty_like(src)

    def k_read(lo, hi):
        src[lo:hi].sum()

    def k_copy(lo, hi):
        np.copyto(dst[lo:hi], src[lo:hi])

    # bytes moved per kernel call
    b_read = N * F32
    b_copy = 2 * N * F32

    rows = []
    for t in THREADS:
        if t > (os.cpu_count() or 1):
            continue
        _run_threaded(k_read, t, N)  # warm-up / page-in
        best_r = min(_run_threaded(k_read, t, N) for _ in range(REPS))
        best_c = min(_run_threaded(k_copy, t, N) for _ in range(REPS))
        rows.append({
            "threads": t,
            "read_GBs": round(b_read / best_r / 1e9, 2),
            "copy_GBs": round(b_copy / best_c / 1e9, 2),
        })
        print(rows[-1], flush=True)

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "thread_scaling.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["threads", "read_GBs", "copy_GBs"])
        w.writeheader()
        w.writerows(rows)
    print("written:", out)


if __name__ == "__main__":
    sys.exit(main())
