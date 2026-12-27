"""Q3: numerical check of the bias-variance decomposition."""
import numpy as np
from common import *


def poly_predictor(M):
    """Return a function that fits degree M and predicts on GRID."""
    return lambda x, y: np.polyval(np.polyfit(x, y, M), GRID)


def table_row(M, S):
    """Return the table entries for one degree."""
    F, b, v, total = bias_variance(poly_predictor(M), S=S)
    return F, {"M": M, "noise": SIGMA ** 2, "bias2": b, "var": v,
               "sum": SIGMA ** 2 + b + v, "total": total}


def main():
    """Produce the Q3 figures and tables."""
    out = {}
    for S in (200, 2000):
        out[str(S)] = []
        for M in (1, 3, 9):
            F, row = table_row(M, S)
            out[str(S)].append(row)
            if S == 200:
                plt.figure(figsize=(7, 4))
                plt.plot(GRID, F[:20].T, color="gray", alpha=0.3, lw=0.8)
                plt.plot(GRID, f_true(GRID), "g", lw=2, label="true f*")
                plt.plot(GRID, F.mean(axis=0), "r--", lw=2, label="average fit")
                plt.ylim(-2.5, 2.5)
                plt.xlabel("x")
                plt.ylabel("y")
                plt.title(f"M = {M}: 20 individual fits")
                plt.legend()
                savefig(f"Q3b_fits_M{M}")

    degrees = list(range(13))
    rows = [table_row(M, 200)[1] for M in degrees]
    b = np.array([r["bias2"] for r in rows])
    v = np.array([r["var"] for r in rows])
    plt.figure(figsize=(7, 4))
    for values, label in [(b, "Bias^2"), (v, "Variance"), (b + v, "Sum")]:
        plt.semilogy(degrees, values, "o-", label=label)
    plt.xlabel("Degree M")
    plt.ylabel("Value (log scale)")
    plt.legend()
    savefig("Q3f_bias_var_vs_degree")
    out["all"] = rows
    save_json("q3", out)
    for S in ("200", "2000"):
        print(f"\nQ3(c, e): S = {S}")
        for r in out[S]:
            print("  " + "  ".join(f"{k}={v:.5g}" for k, v in r.items()))


if __name__ == "__main__":
    main()
