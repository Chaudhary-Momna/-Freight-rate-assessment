"""
train_model.py - Freight rate prediction (XGBoost + GridSearchCV + K-fold CV + outlier handling)

Run:
    python train_model.py              # full grid
    python train_model.py --quick      # small grid for a fast smoke test
    python score.py --predictions validation_predictions.csv \
        --december-predictions data/december-chart-inputs.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from xgboost import XGBRegressor

TARGET = "posted_rate"
SEED = 42
N_FOLDS = 5
CLIP_QUANTILES = (0.005, 0.995)     # winsorize features at 0.5% / 99.5% (bounds learned on TRAIN only)
TARGET_IQR_MULT = 3.0               # drop training rows whose rate-per-mile is beyond 3 x IQR


# --------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------
def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise cleaning + feature engineering (no fitted state)."""
    df = df.copy()
    df["weight"] = df["weight"].abs()                         # negative weights -> positive
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    safe_dist = df["distance"].replace(0, np.nan)
    df["weight_per_mile"] = (df["weight"] / safe_dist).fillna(0.0)
    df["log_distance"] = np.log1p(df["distance"])

    # Calendar features (a raw ordinal date would not extrapolate with trees)
    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_of_month"] = df["date"].dt.day
    df["day_of_year"] = df["date"].dt.dayofyear
    return df


def remove_target_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """TRAIN ONLY. Drop rows with non-positive/invalid targets or an extreme
    rate-per-mile (IQR rule). Never applied to validation/December rows."""
    df = df.dropna(subset=[TARGET, "distance"])
    df = df[(df[TARGET] > 0) & (df["distance"] > 0)]
    rpm = df[TARGET] / df["distance"]
    q1, q3 = rpm.quantile([0.25, 0.75])
    iqr = q3 - q1
    keep = rpm.between(q1 - TARGET_IQR_MULT * iqr, q3 + TARGET_IQR_MULT * iqr)
    print(f"Target outliers removed: {(~keep).sum():,} of {len(df):,} rows")
    return df[keep].reset_index(drop=True)


class FeatureBuilder:
    """Fits clip bounds + median imputer + dummy columns on TRAIN, then applies
    the exact same transformation to any other frame."""

    def __init__(self, numeric_cols, cat_cols, impute_cols, clip_cols):
        self.numeric_cols = list(numeric_cols)
        self.cat_cols = list(cat_cols)
        self.impute_cols = list(impute_cols)
        self.clip_cols = list(clip_cols)
        self.imputer = SimpleImputer(strategy="median")
        self.bounds_: dict[str, tuple[float, float]] = {}
        self.columns_: list[str] = []

    def _clip(self, df: pd.DataFrame) -> pd.DataFrame:
        for col, (lo, hi) in self.bounds_.items():
            df[col] = df[col].clip(lo, hi)
        return df

    def _assemble(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self._clip(clean_and_engineer(df))
        if self.impute_cols:
            df[self.impute_cols] = self.imputer.transform(df[self.impute_cols])
        # log_distance must follow the clipped distance
        df["log_distance"] = np.log1p(df["distance"])
        X = df[self.numeric_cols].copy()
        dummies = pd.get_dummies(df[self.cat_cols], dtype=float)
        return pd.concat([X, dummies], axis=1)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        tmp = clean_and_engineer(df)
        lo_q, hi_q = CLIP_QUANTILES
        self.bounds_ = {c: (float(tmp[c].quantile(lo_q)), float(tmp[c].quantile(hi_q)))
                        for c in self.clip_cols}
        tmp = self._clip(tmp)
        if self.impute_cols:
            self.imputer.fit(tmp[self.impute_cols])      # SimpleImputer(strategy='median')
        X = self._assemble(df)
        self.columns_ = list(X.columns)
        return X

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        # reindex = get_dummies alignment: missing dummy cols -> 0, unseen categories dropped
        return self._assemble(df).reindex(columns=self.columns_, fill_value=0.0)


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def get_grid(quick: bool) -> dict:
    if quick:
        return {"max_depth": [4, 6], "learning_rate": [0.05, 0.1],
                "n_estimators": [300], "objective": ["reg:absoluteerror"]}
    return {
        "max_depth": [4, 6, 8],
        "learning_rate": [0.03, 0.05, 0.1],
        "n_estimators": [300, 600, 1000],
        # absoluteerror optimizes MAE directly and is robust to remaining outliers
        "objective": ["reg:squarederror", "reg:absoluteerror"],
    }


def train(name: str, train_df: pd.DataFrame, builder: FeatureBuilder, quick: bool):
    print(f"\n===== {name} =====")
    X = builder.fit_transform(train_df)
    y = train_df[TARGET].values
    print(f"Features ({X.shape[1]}): {builder.columns_[:12]}{' ...' if X.shape[1] > 12 else ''}")

    # 80/20 hold-out for an honest final check
    X_tr, X_ho, y_tr, y_ho = train_test_split(X, y, test_size=0.2, random_state=SEED)

    base = XGBRegressor(tree_method="hist", subsample=0.8, colsample_bytree=0.8,
                        random_state=SEED, n_jobs=-1)

    # K-fold GridSearchCV on the 80% portion only
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    search = GridSearchCV(base, get_grid(quick), scoring="neg_mean_absolute_error",
                          cv=kf, n_jobs=1, verbose=1)
    search.fit(X_tr, y_tr)
    print("Best params:", search.best_params_)
    print(f"Best {N_FOLDS}-fold CV MAE (grid search): {-search.best_score_:,.2f}")

    # Hold-out MAE (the 20% split)
    mae = mean_absolute_error(y_ho, search.best_estimator_.predict(X_ho))
    print(f"Hold-out (20%) MAE: {mae:,.2f}")

    # K-fold CV of the winning config over ALL labeled data (mean +/- std)
    scores = -cross_val_score(XGBRegressor(**{**base.get_params(), **search.best_params_}),
                              X, y, scoring="neg_mean_absolute_error", cv=kf, n_jobs=1)
    print(f"{N_FOLDS}-fold CV MAE on all data: {scores.mean():,.2f} +/- {scores.std():,.2f} "
          f"(folds: {np.round(scores, 2).tolist()})")

    # Refit best config on 100% of cleaned labeled data for final predictions
    final = XGBRegressor(**{**base.get_params(), **search.best_params_})
    final.fit(X, y)
    return final, builder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="train-test.csv")
    ap.add_argument("--validation", default="validation.csv")
    ap.add_argument("--december", default="december_chart_inputs.csv")
    ap.add_argument("--out", default="validation_predictions.csv")
    ap.add_argument("--quick", action="store_true", help="small grid for a fast test run")
    args = ap.parse_args()

    train_df = pd.read_csv(args.train)
    val_df = pd.read_csv(args.validation)
    train_df = remove_target_outliers(train_df)

    # ---- Main model: every feature present in BOTH train and validation
    optional_num = [c for c in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
                                "market_index", "quote_signal"]
                    if c in train_df.columns and c in val_df.columns]
    base_num = ["distance", "weight", "weight_per_mile", "log_distance",
                "month", "day_of_week", "day_of_month", "day_of_year"]
    impute_main = [c for c in ["market_index", "quote_signal"] if c in optional_num]
    clip_main = ["distance", "weight", "weight_per_mile"] + impute_main
    cat = ["equipment", "pickup", "delivery"]

    model, fb = train("MAIN MODEL (validation.csv)", train_df,
                      FeatureBuilder(base_num + optional_num, cat, impute_main, clip_main),
                      args.quick)

    preds = np.clip(model.predict(fb.transform(val_df)), 1.0, None)   # scorer needs > 0
    pd.DataFrame({"load_id": val_df["load_id"], "predicted_rate": preds}).to_csv(args.out, index=False)
    print(f"Saved {args.out} ({len(preds):,} rows)")

    # ---- December model: only features that exist in december_chart_inputs.csv
    dec_df = pd.read_csv(args.december)
    dec_model, dec_fb = train("DECEMBER MODEL (no market_index / quote_signal)", train_df,
                              FeatureBuilder(base_num, cat, [], ["distance", "weight", "weight_per_mile"]),
                              args.quick)
    dec_df["predicted_rate"] = np.clip(dec_model.predict(dec_fb.transform(dec_df)), 1.0, None)
    dec_df.to_csv(args.december, index=False)    # keeps the original 7 columns/order
    print(f"Saved {args.december}")


if __name__ == "__main__":
    main()