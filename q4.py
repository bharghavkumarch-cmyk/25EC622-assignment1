"""Q4: exploratory analysis of California Housing."""
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from common import *


def load_data():
    """Load via scikit-learn; if offline, rebuild from data/housing.csv."""
    try:
        return fetch_california_housing(as_frame=True).frame, "scikit-learn"
    except OSError:
        h = pd.read_csv("data/housing.csv")
        hh = h["households"]
        df = pd.DataFrame({
            "MedInc": h["median_income"], "HouseAge": h["housing_median_age"],
            "AveRooms": h["total_rooms"] / hh, "AveBedrms": h["total_bedrooms"] / hh,
            "Population": h["population"], "AveOccup": h["population"] / hh,
            "Latitude": h["latitude"], "Longitude": h["longitude"],
            "MedHouseVal": h["median_house_value"] / 100000})
        return df, "public CSV copy"


def plot_all(df):
    """Histograms, correlation heatmap and map."""
    target = df["MedHouseVal"]
    plt.figure(figsize=(7, 4))
    plt.hist(target, bins=60)
    plt.xlabel("Median house value ($100,000)")
    plt.ylabel("Block groups")
    savefig("Q4b_target")

    df.drop(columns="MedHouseVal").hist(bins=60, figsize=(10, 9))
    for ax in plt.gcf().axes:
        ax.set_yscale("log")
        ax.set_ylabel("count (log)")
    savefig("Q4c_predictors")

    corr = df.corr()
    plt.figure(figsize=(8, 7))
    plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar()
    plt.xticks(range(len(corr)), corr.columns, rotation=60)
    plt.yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            plt.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    savefig("Q4d_correlation")

    plt.figure(figsize=(7, 6))
    plt.scatter(df["Longitude"], df["Latitude"], c=target, s=3, cmap="viridis")
    plt.colorbar(label="House value ($100,000)")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    savefig("Q4e_map")


def leakage(df):
    """Compare train-only and full-data standardization on the test set."""
    X = df.drop(columns="MedHouseVal")
    train, test = train_test_split(X, test_size=0.2, random_state=SEED)
    a = ((test - train.mean()) / train.std(ddof=0)).mean()
    b = ((test - X.mean()) / X.std(ddof=0)).mean()
    return pd.DataFrame({"train_only": a, "full_data": b, "difference": a - b})


def main():
    """Produce the Q4 figures and numbers."""
    df, source = load_data()
    plot_all(df)
    summary = df.describe().T
    summary.insert(0, "dtype", df.dtypes.astype(str))
    summary.insert(1, "missing", df.isna().sum())
    top = float(df["MedHouseVal"].max())
    leak = leakage(df)
    print(f"Source: {source}, shape: {df.shape}\n")
    print(summary.T.to_string())
    print(f"\nQ4(b): target maximum = {top}")
    print("\nQ4(d):\n", df.corr().round(2).to_string())
    print("\nQ4(f):\n", leak.to_string())
    save_json("q4", {"source": source, "shape": df.shape,
                     "summary": summary.to_dict("index"), "target_max": top,
                     "at_max": int(np.isclose(df["MedHouseVal"], top).sum()),
                     "corr": df.corr().to_dict(), "leak": leak.to_dict("index")})


if __name__ == "__main__":
    main()
