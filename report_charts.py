from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from train_and_predict import FEATURE_COLS, build_daily_market_map, build_features

OUT_DIR = Path("report_charts")
OUT_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 160,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#D9E2E4",
    "grid.linewidth": 0.7,
})

TEAL = "#064A56"
CORAL = "#C84B31"


def plot_quote_signal_flip(train_df):
    df = train_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["rpm"] = df["posted_rate"] / df["distance"]
    df["month"] = df["date"].dt.to_period("M").astype(str)

    monthly_corr = df.groupby("month").apply(
        lambda g: g["quote_signal"].corr(g["rpm"]), include_groups=False
    )
    colors = [TEAL if v >= 0 else CORAL for v in monthly_corr.values]

    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    bars = ax.bar(monthly_corr.index, monthly_corr.values, color=colors, width=0.68)
    ax.axhline(0, color="#222222", linewidth=1.0)
    ax.set_title("Monthly Correlation: quote_signal vs. Rate-per-Mile (RPM)", loc="left", fontweight="bold", pad=10)
    ax.set_ylabel("Pearson Correlation (r)")
    ax.set_ylim(-0.65, 0.65)
    ax.tick_params(axis="x", rotation=30)

    for bar, val in zip(bars, monthly_corr.values):
        va = "bottom" if val >= 0 else "top"
        offset = 0.02 if val >= 0 else -0.02
        ax.text(bar.get_x() + bar.get_width() / 2, val + offset, f"{val:+.2f}", ha="center", va=va, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "01_quote_signal_flip.png", bbox_inches="tight")
    plt.close(fig)


def plot_market_shift_and_outliers(train_df, val_df):
    tr = train_df.copy()
    va = val_df.copy()
    tr["date"] = pd.to_datetime(tr["date"])
    va["date"] = pd.to_datetime(va["date"])
    tr["rpm"] = tr["posted_rate"] / tr["distance"]

    tr_m = tr.groupby(tr["date"].dt.to_period("M").astype(str))["market_index"].mean()
    va_m = va.groupby(va["date"].dt.to_period("M").astype(str))["market_index"].mean()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    axes[0].plot(tr_m.index, tr_m.values, marker="o", color=TEAL, linewidth=2.2, label="Train (Jan-Oct)")
    axes[0].plot(va_m.index, va_m.values, marker="s", color=CORAL, linewidth=2.2, label="Validation (Nov-Dec)")
    axes[0].set_title("A. Monthly Mean market_index Shift", loc="left", fontweight="bold")
    axes[0].set_ylabel("market_index")
    axes[0].tick_params(axis="x", rotation=35)
    axes[0].legend(frameon=False)

    clipped = np.clip(tr["rpm"], 0.0, 5.0)
    axes[1].hist(clipped, bins=60, color=TEAL, alpha=0.82, edgecolor="white", linewidth=0.3)
    axes[1].axvline(1.2, color=CORAL, linestyle="--", linewidth=1.6, label="Training cutoff (1.2 / 4.0)")
    axes[1].axvline(4.0, color=CORAL, linestyle="--", linewidth=1.6)
    axes[1].set_title("B. Training RPM Distribution (clipped at $5/mi)", loc="left", fontweight="bold")
    axes[1].set_xlabel("posted_rate / distance ($/mi)")
    axes[1].set_ylabel("Load Count")
    axes[1].legend(frameon=False)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "02_market_shift_and_outliers.png", bbox_inches="tight")
    plt.close(fig)


def plot_holdout_and_importance(train_df, val_df):
    dates = pd.to_datetime(train_df["date"])
    tr_raw = train_df[dates < "2025-09-01"].copy()
    va_raw = train_df[dates >= "2025-09-01"].copy()

    wt_medians = tr_raw.groupby("equipment")["weight"].apply(lambda s: s.abs().median()).to_dict()
    all_mkt = build_daily_market_map(train_df, val_df)
    fallback_mkt = float(tr_raw["market_index"].median())

    tr_feat = build_features(tr_raw, wt_medians, all_mkt, fallback_mkt)
    va_feat = build_features(va_raw, wt_medians, all_mkt, fallback_mkt)
    tr_feat["rpm"] = tr_feat["posted_rate"] / tr_feat["distance"]
    va_feat["rpm"] = va_feat["posted_rate"] / va_feat["distance"]

    tr_clean = tr_feat[(tr_feat["rpm"] >= 1.2) & (tr_feat["rpm"] <= 4.0)]
    va_clean = va_feat[(va_feat["rpm"] >= 1.2) & (va_feat["rpm"] <= 4.0)]

    rf = RandomForestRegressor(n_estimators=150, max_depth=16, min_samples_leaf=4, n_jobs=-1, random_state=42)
    rf.fit(tr_clean[FEATURE_COLS], tr_clean["rpm"])

    y_true = va_clean["posted_rate"].values
    y_pred = rf.predict(va_clean[FEATURE_COLS]) * va_clean["distance"].values

    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    ax.scatter(y_true, y_pred, s=8, alpha=0.25, color=TEAL, rasterized=True)
    lim_max = max(y_true.max(), y_pred.max()) * 1.02
    ax.plot([0, lim_max], [0, lim_max], color=CORAL, linestyle="--", linewidth=1.6, label="Perfect fit (y = x)")
    ax.set_title("Chronological Holdout: Actual vs. Predicted\n(Sep-Oct 2025, Clean Rows)", loc="left", fontweight="bold")
    ax.set_xlabel("Actual posted_rate ($)")
    ax.set_ylabel("Predicted posted_rate ($)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "03_holdout_actual_vs_pred.png", bbox_inches="tight")
    plt.close(fig)

    imp = pd.Series(rf.feature_importances_, index=FEATURE_COLS).sort_values(ascending=True).tail(12)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.barh(imp.index, imp.values, color=TEAL, height=0.72)
    ax.set_title("Top 12 Feature Importances (RandomForest on RPM)", loc="left", fontweight="bold", pad=10)
    ax.set_xlabel("Mean Decrease in Impurity")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "04_feature_importance.png", bbox_inches="tight")
    plt.close(fig)


def main():
    train_df = pd.read_csv("data/train-test.csv")
    val_df = pd.read_csv("data/validation.csv")

    plot_quote_signal_flip(train_df)
    plot_market_shift_and_outliers(train_df, val_df)
    plot_holdout_and_importance(train_df, val_df)

    print(f"Saved 4 charts to {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
