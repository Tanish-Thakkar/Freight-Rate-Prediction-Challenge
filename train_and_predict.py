from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    "distance",
    "log_distance",
    "inv_distance",
    "weight_clean",
    "eq_code",
    "market_index_clean",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "hav_dist",
    "dist_ratio",
    "dlat",
    "dlon",
    "dow",
    "dow_sin",
    "dow_cos",
    "dom_sin",
    "dom_cos",
    "doy_sin",
    "doy_cos",
    "is_weekend",
]

EQ_MAP = {"Dry Van": 0, "Flatbed": 1, "Reefer": 2}


def haversine(lat1, lon1, lat2, lon2):
    radius = 3958.8
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2) ** 2
    return 2 * radius * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def build_features(df, wt_medians, daily_mkt_map, fallback_mkt, city_coords=None, is_december=False):
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])

    # December chart inputs omit coordinates and market_index, so map them from historical data
    if is_december:
        if city_coords is None:
            raise ValueError("city_coords is required when is_december=True")
        d["pickup_lat"] = d["pickup"].map(lambda c: city_coords[c][0])
        d["pickup_lon"] = d["pickup"].map(lambda c: city_coords[c][1])
        d["delivery_lat"] = d["delivery"].map(lambda c: city_coords[c][0])
        d["delivery_lon"] = d["delivery"].map(lambda c: city_coords[c][1])
        d["market_index_clean"] = d["date"].map(daily_mkt_map).fillna(fallback_mkt)
    else:
        mapped_mkt = d["date"].map(daily_mkt_map)
        d["market_index_clean"] = d["market_index"].fillna(mapped_mkt).fillna(fallback_mkt)

    d["weight_clean"] = d["weight"].abs().astype(float)
    for eq, med in wt_medians.items():
        mask = (d["equipment"] == eq) & d["weight_clean"].isna()
        d.loc[mask, "weight_clean"] = med
    d["weight_clean"] = d["weight_clean"].fillna(float(np.mean(list(wt_medians.values()))))

    d["dow"] = d["date"].dt.dayofweek
    d["dom"] = d["date"].dt.day
    d["doy"] = d["date"].dt.dayofyear
    d["is_weekend"] = (d["dow"] >= 5).astype(int)
    d["dow_sin"] = np.sin(2 * np.pi * d["dow"] / 7.0)
    d["dow_cos"] = np.cos(2 * np.pi * d["dow"] / 7.0)
    d["dom_sin"] = np.sin(2 * np.pi * d["dom"] / 31.0)
    d["dom_cos"] = np.cos(2 * np.pi * d["dom"] / 31.0)
    d["doy_sin"] = np.sin(2 * np.pi * d["doy"] / 365.25)
    d["doy_cos"] = np.cos(2 * np.pi * d["doy"] / 365.25)

    d["inv_distance"] = 1.0 / np.maximum(d["distance"], 1.0)
    d["log_distance"] = np.log1p(d["distance"])
    d["hav_dist"] = haversine(d["pickup_lat"], d["pickup_lon"], d["delivery_lat"], d["delivery_lon"])
    d["dist_ratio"] = d["distance"] / np.maximum(d["hav_dist"], 1.0)
    d["dlat"] = d["delivery_lat"] - d["pickup_lat"]
    d["dlon"] = d["delivery_lon"] - d["pickup_lon"]

    d["eq_code"] = d["equipment"].map(EQ_MAP).fillna(0).astype(int)
    return d


def build_daily_market_map(*frames):
    combined = pd.concat(
        [f[["date", "market_index"]].assign(date=lambda x: pd.to_datetime(x["date"])) for f in frames]
    )
    return combined.groupby("date")["market_index"].mean().interpolate().bfill().ffill().to_dict()


def evaluate_holdout(name, y_true, y_pred, clean_mask):
    mae_all = mean_absolute_error(y_true, y_pred)
    rmse_all = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2_all = r2_score(y_true, y_pred)

    mae_c = mean_absolute_error(y_true[clean_mask], y_pred[clean_mask])
    rmse_c = float(np.sqrt(mean_squared_error(y_true[clean_mask], y_pred[clean_mask])))
    r2_c = r2_score(y_true[clean_mask], y_pred[clean_mask])

    print(
        f"{name:16s} | ALL: MAE=${mae_all:6.2f}, RMSE=${rmse_all:6.2f}, R2={r2_all:.4f} "
        f"| CLEAN: MAE=${mae_c:6.2f}, RMSE=${rmse_c:6.2f}, R2={r2_c:.4f}"
    )


def main():
    train_df = pd.read_csv(Path("data/train-test.csv"))
    val_df = pd.read_csv(Path("data/validation.csv"))
    dec_df = pd.read_csv(Path("december-chart-inputs.csv"))
    template_df = pd.read_csv(Path("validation-predictions-template.csv"))

    print(f"Loaded train: {train_df.shape}, val: {val_df.shape}, dec: {dec_df.shape}")

    # Chronological holdout split: Jan-Aug train, Sep-Oct validation
    dates = pd.to_datetime(train_df["date"])
    tr_raw = train_df[dates < "2025-09-01"].copy()
    va_raw = train_df[dates >= "2025-09-01"].copy()

    wt_medians_cv = tr_raw.groupby("equipment")["weight"].apply(lambda s: s.abs().median()).to_dict()
    tr_mkt_daily = build_daily_market_map(tr_raw)
    all_mkt_daily = build_daily_market_map(train_df, val_df)
    fallback_mkt_cv = float(tr_raw["market_index"].median())

    tr_feat = build_features(tr_raw, wt_medians_cv, tr_mkt_daily, fallback_mkt_cv)
    va_feat = build_features(va_raw, wt_medians_cv, all_mkt_daily, fallback_mkt_cv)
    tr_feat["rpm"] = tr_feat["posted_rate"] / tr_feat["distance"]
    va_feat["rpm"] = va_feat["posted_rate"] / va_feat["distance"]

    # Exclude extreme rate-per-mile outliers from training only
    tr_clean = tr_feat[(tr_feat["rpm"] >= 1.2) & (tr_feat["rpm"] <= 4.0)]
    va_clean_mask = ((va_feat["rpm"] >= 1.2) & (va_feat["rpm"] <= 4.0)).values
    y_va = va_feat["posted_rate"].values

    print("\nChronological Holdout (Train: Jan-Aug 2025 | Val: Sep-Oct 2025)")
    ridge = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))])
    ridge.fit(tr_clean[FEATURE_COLS], tr_clean["rpm"])
    evaluate_holdout("Ridge", y_va, ridge.predict(va_feat[FEATURE_COLS]) * va_feat["distance"].values, va_clean_mask)

    rf_cv = RandomForestRegressor(n_estimators=120, max_depth=14, min_samples_leaf=5, n_jobs=-1, random_state=42)
    rf_cv.fit(tr_clean[FEATURE_COLS], tr_clean["rpm"])
    evaluate_holdout("RandomForest", y_va, rf_cv.predict(va_feat[FEATURE_COLS]) * va_feat["distance"].values, va_clean_mask)

    # Train final model on all clean rows (Jan-Oct 2025)
    city_coords = {}
    for df in (train_df, val_df):
        for c, lat, lon in zip(df["pickup"], df["pickup_lat"], df["pickup_lon"]):
            city_coords[c] = (float(lat), float(lon))
        for c, lat, lon in zip(df["delivery"], df["delivery_lat"], df["delivery_lon"]):
            city_coords[c] = (float(lat), float(lon))

    wt_medians_full = train_df.groupby("equipment")["weight"].apply(lambda s: s.abs().median()).to_dict()
    fallback_mkt_full = float(train_df["market_index"].median())

    full_tr = build_features(train_df, wt_medians_full, all_mkt_daily, fallback_mkt_full)
    full_va = build_features(val_df, wt_medians_full, all_mkt_daily, fallback_mkt_full)
    full_dec = build_features(dec_df, wt_medians_full, all_mkt_daily, fallback_mkt_full, city_coords=city_coords, is_december=True)

    full_tr["rpm"] = full_tr["posted_rate"] / full_tr["distance"]
    full_tr_clean = full_tr[(full_tr["rpm"] >= 1.2) & (full_tr["rpm"] <= 4.0)]

    print(f"\nTraining final RandomForest on {len(full_tr_clean):,} clean rows...")
    final_model = RandomForestRegressor(
        n_estimators=200,
        max_depth=16,
        min_samples_leaf=4,
        n_jobs=-1,
        random_state=42,
    )
    final_model.fit(full_tr_clean[FEATURE_COLS], full_tr_clean["rpm"])

    val_pred_rate = np.round(final_model.predict(full_va[FEATURE_COLS]) * full_va["distance"].values, 2)
    sub = pd.DataFrame({"load_id": val_df["load_id"].values, "predicted_rate": val_pred_rate})
    sub = template_df[["load_id"]].merge(sub, on="load_id", how="left")
    sub.to_csv("validation_predictions.csv", index=False)

    dec_out = dec_df.copy()
    dec_out["predicted_rate"] = np.round(final_model.predict(full_dec[FEATURE_COLS]) * full_dec["distance"].values, 2)
    dec_out.to_csv("december_chart_inputs_filled.csv", index=False)

    print("Saved: validation_predictions.csv", sub.shape)
    print("Saved: december_chart_inputs_filled.csv", dec_out.shape)


if __name__ == "__main__":
    main()
