"""Q1(b, c): pairwise Euclidean distances, loops vs NumPy."""
import contextlib
import io
import os
import time
import tracemalloc
import numpy as np
from common import plt, savefig


def dist_loop(X):
    """Nested Python loops. X: array (N, d). Returns array (N, N)."""
    N, d = X.shape
    rows = X.tolist()
    D = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            D[i, j] = sum((rows[i][k] - rows[j][k]) ** 2 for k in range(d)) ** 0.5
    return D


def dist_broadcast(X):
    """Broadcasting. X: array (N, d). Returns array (N, N)."""
    diff = X[:, None, :] - X[None, :, :]  # shape (N, N, d)
    return np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))


def dist_expand(X):
    """Norm expansion. X: array (N, d). Returns array (N, N)."""
    sq = np.sum(X ** 2, axis=1)
    D2 = sq[:, None] + sq[None, :] - 2 * X @ X.T
    np.fill_diagonal(D2, 0)  # self-distance is exactly zero
    return np.sqrt(np.maximum(0, D2))


def measure(func, X):
    """Return (result, seconds, peak MB). Time and memory use separate runs."""
    start = time.perf_counter()
    D = func(X)
    seconds = time.perf_counter() - start
    peak = float("nan")
    if func is not dist_loop:  # tracing the loops would be very slow
        tracemalloc.start()
        func(X)
        peak = tracemalloc.get_traced_memory()[1] / 1e6
        tracemalloc.stop()
    return D, seconds, peak


def run(N=2000, d=20, seed=42):
    """Check agreement and print the timing table."""
    X = np.random.default_rng(seed).normal(size=(N, d))
    times = {}
    reference, loop_time, _ = measure(dist_loop, X)
    times["Loops"] = loop_time
    print(f"{'Method':<12}{'Time (s)':>10}{'Speedup':>10}{'Peak MB':>10}{'Agrees':>8}")
    print(f"{'Loops':<12}{loop_time:>10.3f}{1.0:>10.1f}{'-':>10}{'-':>8}")
    for name, func in [("Broadcast", dist_broadcast), ("Expansion", dist_expand)]:
        D, seconds, peak = measure(func, X)
        times[name] = seconds
        agrees = np.allclose(D, reference, rtol=0, atol=1e-10)
        print(f"{name:<12}{seconds:>10.3f}{loop_time / seconds:>10.1f}{peak:>10.0f}{str(agrees):>8}")
    return times


def main():
    """Run the timing, save the table and Q1c figure."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        times = run()
    print(buffer.getvalue())
    os.makedirs("report", exist_ok=True)
    with open("report/q1_results.txt", "w", encoding="utf-8") as f:
        f.write(buffer.getvalue())
    plt.figure(figsize=(7, 4))
    plt.bar_label(plt.bar(list(times), list(times.values())), fmt="%.3f")
    plt.yscale("log")
    plt.ylabel("Time (s), log scale")
    plt.title("Q1(c): pairwise distance execution time")
    savefig("Q1c_timing")


if __name__ == "__main__":
    main()
