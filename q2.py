"""Q2: underfitting and overfitting."""
import numpy as np
from common import *


def rmse(w, x, y):
    """Root mean squared error of polynomial w."""
    return np.sqrt(np.mean((y - np.polyval(w, x)) ** 2))


def curves(train, test, degrees):
    """Return train and test RMSE for each degree."""
    fits = [np.polyfit(*train, M) for M in degrees]
    return [rmse(w, *train) for w in fits], [rmse(w, *test) for w in fits]


def main():
    """Produce the Q2 figures and numbers."""
    rng = np.random.default_rng(SEED)
    train15 = sample(15, rng)
    test = sample(1000, rng)
    train100 = sample(100, rng)

    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    for ax, M in zip(axes.flat, [0, 1, 3, 9]):
        ax.scatter(*train15, color="k", s=20, label="training data")
        ax.plot(GRID, f_true(GRID), "g--", label="true f*")
        ax.plot(GRID, np.polyval(np.polyfit(*train15, M), GRID), "r", label="fit")
        ax.set(xlabel="x", ylabel="y", title=f"Degree M = {M}", ylim=(-2, 2))
        ax.legend(fontsize=8)
    savefig("Q2b_fits")

    degrees = list(range(13))
    out = {}
    for n, train in [(15, train15), (100, train100)]:
        tr, te = curves(train, test, degrees)
        plt.figure(figsize=(7, 4))
        plt.semilogy(degrees, tr, "o-", label="train RMSE")
        plt.semilogy(degrees, te, "s-", label="test RMSE")
        plt.xlabel("Degree M")
        plt.ylabel("RMSE (log scale)")
        plt.title(f"n = {n}")
        plt.legend()
        savefig("Q2c_rmse_n15" if n == 15 else "Q2d_rmse_n100")
        gap = np.array(te) - np.array(tr)
        out[str(n)] = {"train": tr, "test": te, "best_test": int(np.argmin(te)),
                       "best_train": int(np.argmin(tr)), "max_gap": int(np.argmax(gap))}
    save_json("q2", out)
    for n, r in out.items():
        print(f"n = {n}: best test M = {r['best_test']}, best train M = {r['best_train']}, "
              f"largest gap M = {r['max_gap']}")
        for M, (a, b) in enumerate(zip(r["train"], r["test"])):
            print(f"  M={M:2d}  train RMSE={a:.4f}  test RMSE={b:.4f}")


if __name__ == "__main__":
    main()
