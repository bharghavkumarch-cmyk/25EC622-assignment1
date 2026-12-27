"""Q6: ridge regression on the degree-9 polynomial."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from common import *

LAMBDAS = [1e-8, 1e-6, 1e-4, 1e-2, 1.0]


def model(lam, n=15):
    """Pipeline for (1/n)*SSE + lam*||w||^2, hence alpha = n*lam."""
    return make_pipeline(PolynomialFeatures(9, include_bias=False),
                         StandardScaler(), Ridge(alpha=n * lam))


def main():
    """Produce the Q6 figures and numbers."""
    x, y = sample(15, np.random.default_rng(SEED))  # same set as Q2
    raw = np.vander(x, 10, increasing=True)
    scaled = StandardScaler().fit_transform(raw[:, 1:])
    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    for ax, lam in zip(axes.flat, LAMBDAS):
        fit = model(lam).fit(x[:, None], y)
        ax.scatter(x, y, color="k", s=15, label="data")
        ax.plot(GRID, f_true(GRID), "g--", label="true f*")
        ax.plot(GRID, fit.predict(GRID[:, None]), "r", label="ridge")
        ax.set(title=f"lambda = {lam:g}", xlabel="x", ylabel="y", ylim=(-2, 2))
        ax.legend(fontsize=7)
    axes.flat[-1].axis("off")
    savefig("Q6a_ridge_fits")

    rows = []
    for lam in LAMBDAS:
        predict = lambda a, b: model(lam).fit(a[:, None], b).predict(GRID[:, None])
        _, b2, v, total = bias_variance(predict)
        rows.append({"lam": lam, "bias2": b2, "var": v,
                     "sum": SIGMA ** 2 + b2 + v, "total": total})
    plt.figure(figsize=(7, 4))
    for key, label in [("bias2", "Bias^2"), ("var", "Variance")]:
        plt.semilogy(np.log10(LAMBDAS), [r[key] for r in rows], "o-", label=label)
    plt.xlabel("log10(lambda)")
    plt.ylabel("Value (log scale)")
    plt.legend()
    savefig("Q6b_bias_var")
    for r in rows:
        print("  ".join(f"{k}={v:.5g}" for k, v in r.items()))
    save_json("q6", {"cond_raw": np.linalg.cond(raw),
                     "cond_scaled": np.linalg.cond(scaled), "rows": rows})


if __name__ == "__main__":
    main()
