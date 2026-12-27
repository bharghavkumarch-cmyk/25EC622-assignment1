"""Shared settings and helper functions."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED, SIGMA = 42, 0.3
GRID = np.linspace(0, 1, 100)


def f_true(x):
    """True function sin(2*pi*x)."""
    return np.sin(2 * np.pi * x)


def sample(n, rng):
    """Draw n points (x, y) from the data-generating process."""
    x = rng.uniform(0, 1, n)
    return x, f_true(x) + rng.normal(0, SIGMA, n)


def savefig(name):
    """Save the current figure in figures/ and close it."""
    os.makedirs("figures", exist_ok=True)
    plt.tight_layout()
    plt.savefig(f"figures/{name}.png", dpi=180)
    plt.close()


def save_json(name, obj):
    """Save results in report/name.json."""
    os.makedirs("report", exist_ok=True)
    with open(f"report/{name}.json", "w") as f:
        json.dump(obj, f, indent=2, default=float)


def bias_variance(predict, S=200, n=15, seed=SEED):
    """predict(x, y) gives predictions on GRID. Returns (F, bias2, var, total)."""
    rng = np.random.default_rng(seed)
    noise_rng = np.random.default_rng(seed + 1)  # independent test noise
    F = np.array([predict(*sample(n, rng)) for _ in range(S)])
    bias2 = np.mean((F.mean(axis=0) - f_true(GRID)) ** 2)
    var = np.mean(F.var(axis=0))
    y_new = f_true(GRID) + noise_rng.normal(0, SIGMA, F.shape)
    return F, bias2, var, np.mean((y_new - F) ** 2)
