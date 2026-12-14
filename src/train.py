"""Linear Regression və Random Forest modellərinin təlimi, qiymətləndirilməsi və saxlanması.

İşə salmaq:
    python src/train.py
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (
    CATEGORICAL_FEATURES, FEATURES, FIGURES_DIR, MIN_CATEGORY_FREQUENCY,
    MIN_LOCATION_COUNT, MODELS_DIR, NUMERIC_FEATURES, OUTPUTS_DIR,
    RANDOM_STATE, TARGET, TEST_SIZE,
)
from data_prep import clean, load_raw

sns.set_theme(style="whitegrid")


def build_pipeline(model):
    """Preprocessing + model bir Pipeline-da.

    Pipeline fit() zamanı yalnız təlim hissəsini görür, ona görə median, miqyas
    və kateqoriya siyahısı test datasından təsirlənmir (data leakage yoxdur).
    """
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),   # boş rəqəmlər -> median
        ("scaler", StandardScaler()),                    # Linear Regression üçün faydalıdır
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),  # boş -> "unknown"
        ("onehot", OneHotEncoder(handle_unknown="ignore",
                                 min_frequency=MIN_CATEGORY_FREQUENCY,
                                 sparse_output=False)),
    ])
    preprocess = ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])
    return Pipeline([("preprocess", preprocess), ("model", model)])


def evaluate(name, pipe, X_train, y_train, X_test, y_test):
    pred_test = pipe.predict(X_test)
    pred_train = pipe.predict(X_train)
    return {
        "model": name,
        "MAE": mean_absolute_error(y_test, pred_test),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, pred_test))),
        "R2": r2_score(y_test, pred_test),
        "train_MAE": mean_absolute_error(y_train, pred_train),
        "train_RMSE": float(np.sqrt(mean_squared_error(y_train, pred_train))),
        "train_R2": r2_score(y_train, pred_train),
    }, pred_test


def rf_importance_by_feature(pipe):
    """OneHot sütunlarını yenidən əsas xüsusiyyət adı altında toplayır."""
    names = pipe.named_steps["preprocess"].get_feature_names_out()
    imp = pipe.named_steps["model"].feature_importances_
    total = {}
    for name, value in zip(names, imp):
        base = name[5:]  # "num__" / "cat__" prefiksini at
        if name.startswith("cat__"):
            for col in CATEGORICAL_FEATURES:
                if base.startswith(col + "_"):
                    base = col
                    break
        total[base] = total.get(base, 0.0) + float(value)
    return pd.Series(total).sort_values()


def save_fig(fig, name):
    path = FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Saxlanıldı:", path)


def main():
    # 1) Data
    df, _ = clean(load_raw())
    X, y = df[FEATURES], df[TARGET]
    print(f"Təmiz data: {len(df)} sətir")

    # 2) 80% / 20% bölgü (test hissəsi bundan sonra yalnız qiymətləndirmə üçündür)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"Təlim: {len(X_train)} sətir, test: {len(X_test)} sətir")

    # 3) Modellər
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=150, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE
        ),
    }

    rows, preds, fitted = [], {}, {}
    for name, model in models.items():
        print(f"\n{name} təlim olunur...")
        pipe = build_pipeline(model)
        pipe.fit(X_train, y_train)          # preprocessing də yalnız burada öyrənir
        metrics, pred = evaluate(name, pipe, X_train, y_train, X_test, y_test)
        rows.append(metrics)
        preds[name] = pred
        fitted[name] = pipe
        print(f"  Test MAE: {metrics['MAE']:.0f} AZN | RMSE: {metrics['RMSE']:.0f} AZN "
              f"| R2: {metrics['R2']:.4f}")

    results = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\n=== Müqayisə cədvəli (eyni test dəsti) ===")
    print(results.round(4).to_string(index=False))
    results.round(4).to_csv(OUTPUTS_DIR / "metrics.csv", index=False)

    best = results.sort_values("RMSE").iloc[0]["model"]
    print(f"\nRMSE-ə görə daha yaxşı model: {best}")

    # 4) Modelləri saxla (preprocessing daxil)
    paths = {"Linear Regression": "linear_regression.joblib",
             "Random Forest": "random_forest.joblib"}
    for name, pipe in fitted.items():
        joblib.dump(pipe, MODELS_DIR / paths[name], compress=3)
    print("Modellər saxlanıldı:", MODELS_DIR)

    # 5) Streamlit üçün məlumat faylı
    locs = X_train["location"].value_counts()
    meta = {
        "target_description": "bina.az elanındakı satış qiyməti (AZN). Real əməliyyat qiyməti deyil.",
        "features": FEATURES,
        "model_files": paths,
        "best_model": best,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "options": {
            "category": sorted(X_train["category"].dropna().unique().tolist()),
            "location": sorted(locs[locs >= MIN_LOCATION_COUNT].index.tolist()),
            "title_deed": sorted(X_train["title_deed"].dropna().unique().tolist()),
            "repair": sorted(X_train["repair"].dropna().unique().tolist()),
            "mortgage": sorted(X_train["mortgage"].dropna().unique().tolist()),
        },
        "ranges": {c: [float(X_train[c].min()), float(X_train[c].max())] for c in NUMERIC_FEATURES},
        "metrics": json.loads(results.round(4).to_json(orient="records")),
    }
    (MODELS_DIR / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 6) Qrafiklər
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, m in zip(axes, ["MAE", "RMSE", "R2"]):
        bars = ax.bar(results["model"], results[m], color=["#4C78A8", "#F58518"])
        ax.set_title(m + (" (AZN)" if m != "R2" else ""))
        ax.tick_params(axis="x", rotation=15)
        for b, v in zip(bars, results[m]):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                    f"{v:.3f}" if m == "R2" else f"{v:,.0f}".replace(",", " "),
                    ha="center", va="bottom")
    fig.suptitle("Modellərin test dəstində müqayisəsi")
    save_fig(fig, "07_model_comparison.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    lim = [float(min(y_test.min(), 0)), float(y_test.max())]
    for ax, (name, pred) in zip(axes, preds.items()):
        ax.scatter(y_test, pred, s=6, alpha=0.3)
        ax.plot(lim, lim, color="red", linewidth=1)
        ax.set_xlabel("Faktiki qiymət (AZN)")
        ax.set_ylabel("Proqnoz (AZN)")
        ax.set_title(name)
    fig.suptitle("Faktiki və proqnoz qiymət (test dəsti)")
    save_fig(fig, "08_actual_vs_predicted.png")

    imp = rf_importance_by_feature(fitted["Random Forest"])
    fig, ax = plt.subplots(figsize=(7, 4))
    imp.plot.barh(ax=ax)
    ax.set_title("Random Forest: xüsusiyyətlərin əhəmiyyəti")
    save_fig(fig, "09_rf_feature_importance.png")

    print("\nHazırdır. İndi interfeysi aça bilərsən: streamlit run app.py")


if __name__ == "__main__":
    main()
