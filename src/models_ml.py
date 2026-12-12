"""Klasik ve Topluluk (Ensemble) Regresyon Modellerinin Sistematik Optimizasyonu.

Modeller:
- OLS (Tam vs VIF-indirgenmiş çoklu doğrusal bağlantı testi)
- Ridge Regresyon (L2 ceza parametresi alpha optimizasyonu)
- Lasso Regresyon (L1 seyreltme ve alpha optimizasyonu)
- Random Forest Regresyon (GroupKFold CV + derinlik/ağaç duyarlılık ablasyonu)
- XGBoost Regresyon (GroupKFold CV + öğrenme hızı/derinlik/düzenlileştirme optimizasyonu)
- CatBoost Regresyon (Optuna ile 20 deneme, GroupKFold CV; hata durumunda HistGradientBoosting yedeği)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
import optuna
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor

from src.config import PLOTS_DIR, RANDOM_STATE, TABLES_DIR
from src.metrics import compute_regression_metrics
from src.preprocessing import PreprocessedData

optuna.logging.set_verbosity(optuna.logging.WARNING)
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


@dataclass
class MLModelsResult:
    """Optimize edilmiş ML modelleri, test tahminleri ve ablasyon tabloları."""

    models: dict[str, object]
    metrics_rows: list[dict]
    test_preds: dict[str, np.ndarray]
    best_params: dict[str, dict]
    diagnostics: dict


def _evaluate_all_splits(
    model_name: str,
    model,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    n_features: int,
) -> tuple[list[dict], np.ndarray]:
    """Modeli Train / Val / Test üzerinde tüm metriklerle değerlendirir."""
    rows = []
    test_pred = np.array([])
    for split_name, X_s, y_s in [
        ("Train", X_train, y_train),
        ("Validation", X_val, y_val),
        ("Test", X_test, y_test),
    ]:
        pred = model.predict(X_s)
        if split_name == "Test":
            test_pred = np.asarray(pred, dtype=float)
        m = compute_regression_metrics(y_s, pred, n_features)
        rows.append({"Model": model_name, "Split": split_name, **m})
    return rows, test_pred


def optimize_linear_models(pp: PreprocessedData) -> tuple[dict, list[dict], dict, dict, dict]:
    """OLS (VIF etkisi), Ridge (L2) ve Lasso (L1) optimizasyonunu yürütür."""
    n_feat = pp.X_train.shape[1]
    n_vif = len(pp.vif_reduced_features)

    ols_full = LinearRegression().fit(pp.X_train, pp.y_train)
    ols_vif = LinearRegression().fit(pp.X_train[pp.vif_reduced_features], pp.y_train)

    cond_full = float(np.linalg.cond(pp.X_train.to_numpy()))
    cond_vif = float(np.linalg.cond(pp.X_train[pp.vif_reduced_features].to_numpy()))

    ridge_alphas = np.logspace(-3, 4, 41)
    lasso_alphas = np.logspace(-4, 0.5, 41)

    ridge_sweep, ridge_coefs = [], []
    for a in ridge_alphas:
        m = Ridge(alpha=float(a), random_state=RANDOM_STATE).fit(pp.X_train, pp.y_train)
        tr_m = compute_regression_metrics(pp.y_train, m.predict(pp.X_train), n_feat)
        va_m = compute_regression_metrics(pp.y_val, m.predict(pp.X_val), n_feat)
        ridge_sweep.append({"alpha": float(a), "Train_RMSE": tr_m["RMSE"], "Val_RMSE": va_m["RMSE"], "Val_R2": va_m["R2"]})
        ridge_coefs.append(m.coef_.copy())

    ridge_df = pd.DataFrame(ridge_sweep)
    best_ridge_alpha = float(ridge_df.loc[ridge_df["Val_RMSE"].idxmin(), "alpha"])
    best_ridge = Ridge(alpha=best_ridge_alpha, random_state=RANDOM_STATE).fit(pp.X_train, pp.y_train)

    lasso_sweep, lasso_coefs = [], []
    for a in lasso_alphas:
        m = Lasso(alpha=float(a), max_iter=15000, random_state=RANDOM_STATE).fit(pp.X_train, pp.y_train)
        tr_m = compute_regression_metrics(pp.y_train, m.predict(pp.X_train), n_feat)
        va_m = compute_regression_metrics(pp.y_val, m.predict(pp.X_val), n_feat)
        nonzero = int(np.sum(np.abs(m.coef_) > 1e-6))
        lasso_sweep.append({"alpha": float(a), "Train_RMSE": tr_m["RMSE"], "Val_RMSE": va_m["RMSE"], "Val_R2": va_m["R2"], "NonZero_Features": nonzero})
        lasso_coefs.append(m.coef_.copy())

    lasso_df = pd.DataFrame(lasso_sweep)
    best_lasso_alpha = float(lasso_df.loc[lasso_df["Val_RMSE"].idxmin(), "alpha"])
    best_lasso = Lasso(alpha=best_lasso_alpha, max_iter=15000, random_state=RANDOM_STATE).fit(pp.X_train, pp.y_train)

    metrics_rows = []
    test_preds = {}
    for name, mdl, X_tr_s, X_va_s, X_te_s, nf in [
        (f"OLS_Tam_{n_feat}_Oznitelik", ols_full, pp.X_train, pp.X_val, pp.X_test, n_feat),
        (f"OLS_VIF_Indirgenmis_{n_vif}", ols_vif, pp.X_train[pp.vif_reduced_features], pp.X_val[pp.vif_reduced_features], pp.X_test[pp.vif_reduced_features], n_vif),
        ("Ridge_Regresyon_Opt", best_ridge, pp.X_train, pp.X_val, pp.X_test, n_feat),
        ("Lasso_Regresyon_Opt", best_lasso, pp.X_train, pp.X_val, pp.X_test, n_feat),
    ]:
        r, tp = _evaluate_all_splits(name, mdl, X_tr_s, pp.y_train, X_va_s, pp.y_val, X_te_s, pp.y_test, nf)
        metrics_rows.extend(r)
        test_preds[name] = tp

    ridge_df.to_csv(TABLES_DIR / "ridge_alpha_sweep.csv", index=False)
    lasso_df.to_csv(TABLES_DIR / "lasso_alpha_sweep.csv", index=False)
    _plot_linear_optimization(ridge_df, best_ridge_alpha, np.array(ridge_coefs), lasso_df, best_lasso_alpha, np.array(lasso_coefs), pp.feature_names)

    models = {"OLS_Full": ols_full, "OLS_VIF": ols_vif, "Ridge": best_ridge, "Lasso": best_lasso}
    best_params = {
        "Ridge": {"alpha": best_ridge_alpha},
        "Lasso": {"alpha": best_lasso_alpha, "nonzero_features": int(np.sum(np.abs(best_lasso.coef_) > 1e-6))},
    }
    diag = {
        "condition_number_full": round(cond_full, 2),
        "condition_number_vif_reduced": round(cond_vif, 2),
        "ols_full_max_abs_coef": round(float(np.max(np.abs(ols_full.coef_))), 4),
        "ridge_max_abs_coef": round(float(np.max(np.abs(best_ridge.coef_))), 4),
    }
    return models, metrics_rows, test_preds, best_params, diag


def _optimize_catboost_optuna(pp: PreprocessedData, gkf: GroupKFold) -> tuple[object, dict, float, str]:
    """Optuna (20 deneme, GroupKFold) ile CatBoostRegressor optimize eder; hata halinde HistGradientBoosting kullanır."""
    try:
        from catboost import CatBoostRegressor

        def objective(trial: optuna.Trial) -> float:
            params = {
                "iterations": trial.suggest_int("iterations", 300, 900, step=150),
                "depth": trial.suggest_int("depth", 4, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 15.0, log=True),
                "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                "random_seed": RANDOM_STATE,
                "verbose": 0,
            }
            rmses = []
            for tr_i, va_i in gkf.split(pp.X_train, pp.y_train, groups=pp.groups_train):
                m = CatBoostRegressor(**params)
                m.fit(pp.X_train.iloc[tr_i], pp.y_train[tr_i])
                pred = m.predict(pp.X_train.iloc[va_i])
                rmses.append(float(np.sqrt(mean_squared_error(pp.y_train[va_i], pred))))
            return float(np.mean(rmses))

        sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
        study = optuna.create_study(direction="minimize", sampler=sampler)
        study.optimize(objective, n_trials=20, show_progress_bar=False)

        best_p = {**study.best_params, "random_seed": RANDOM_STATE, "verbose": 0}
        best_cb = CatBoostRegressor(**best_p)
        best_cb.fit(pp.X_train, pp.y_train)
        study.trials_dataframe().to_csv(TABLES_DIR / "catboost_optuna_trials.csv", index=False)
        return best_cb, study.best_params, round(float(study.best_value), 4), "CatBoostRegressor"
    except Exception as exc:
        print(f"[UYARI] CatBoost çalıştırılamadı ({exc}); HistGradientBoostingRegressor yedeği kullanılıyor.")
        hgb = HistGradientBoostingRegressor(max_iter=400, max_depth=6, learning_rate=0.05, random_state=RANDOM_STATE)
        hgb.fit(pp.X_train, pp.y_train)
        return hgb, {"max_iter": 400, "max_depth": 6, "learning_rate": 0.05}, float("nan"), "HistGradientBoostingRegressor"


def optimize_tree_models(pp: PreprocessedData) -> tuple[dict, list[dict], dict, dict, dict]:
    """Random Forest, XGBoost ve CatBoost (Optuna) için GroupKFold CV optimizasyonu."""
    n_feat = pp.X_train.shape[1]
    gkf = GroupKFold(n_splits=5)

    # Random Forest derinlik duyarlılığı + RandomizedSearchCV
    rf_depth_curve = []
    for d in [3, 5, 7, 9, 12, 15, 20, None]:
        rf_tmp = RandomForestRegressor(n_estimators=120, max_depth=d, min_samples_leaf=3, n_jobs=-1, random_state=RANDOM_STATE)
        rf_tmp.fit(pp.X_train, pp.y_train)
        tr_r = compute_regression_metrics(pp.y_train, rf_tmp.predict(pp.X_train), n_feat)
        va_r = compute_regression_metrics(pp.y_val, rf_tmp.predict(pp.X_val), n_feat)
        rf_depth_curve.append({"max_depth": "None" if d is None else str(d), "depth_num": 28 if d is None else d, "Train_RMSE": tr_r["RMSE"], "Val_RMSE": va_r["RMSE"], "Val_R2": va_r["R2"]})
    rf_depth_df = pd.DataFrame(rf_depth_curve)

    rf_search = RandomizedSearchCV(
        RandomForestRegressor(n_jobs=-1, random_state=RANDOM_STATE),
        param_distributions={"n_estimators": [150, 250, 350], "max_depth": [8, 10, 12, 16, 20], "min_samples_split": [2, 5, 10], "min_samples_leaf": [1, 2, 4, 8], "max_features": [0.5, 0.7, 0.85, 1.0]},
        n_iter=20, cv=gkf, scoring="neg_root_mean_squared_error", random_state=RANDOM_STATE, n_jobs=1,
    )
    rf_search.fit(pp.X_train, pp.y_train, groups=pp.groups_train)
    best_rf = rf_search.best_estimator_

    # XGBoost derinlik duyarlılığı + RandomizedSearchCV
    xgb_depth_curve = []
    for d in [2, 3, 4, 5, 6, 8, 10]:
        xgb_tmp = XGBRegressor(n_estimators=300, max_depth=d, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, reg_lambda=3.0, random_state=RANDOM_STATE, n_jobs=-1)
        xgb_tmp.fit(pp.X_train, pp.y_train)
        tr_r = compute_regression_metrics(pp.y_train, xgb_tmp.predict(pp.X_train), n_feat)
        va_r = compute_regression_metrics(pp.y_val, xgb_tmp.predict(pp.X_val), n_feat)
        xgb_depth_curve.append({"max_depth": d, "Train_RMSE": tr_r["RMSE"], "Val_RMSE": va_r["RMSE"], "Val_R2": va_r["R2"]})
    xgb_depth_df = pd.DataFrame(xgb_depth_curve)

    xgb_search = RandomizedSearchCV(
        XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        param_distributions={"n_estimators": [200, 350, 500, 700], "max_depth": [3, 4, 5, 6, 8], "learning_rate": [0.02, 0.03, 0.05, 0.08], "subsample": [0.7, 0.8, 0.9], "colsample_bytree": [0.6, 0.8, 1.0], "min_child_weight": [3, 5, 10, 15], "reg_alpha": [0.05, 0.2, 1.0], "reg_lambda": [1.0, 3.0, 10.0, 20.0]},
        n_iter=28, cv=gkf, scoring="neg_root_mean_squared_error", random_state=RANDOM_STATE, n_jobs=1,
    )
    xgb_search.fit(pp.X_train, pp.y_train, groups=pp.groups_train)
    best_xgb = xgb_search.best_estimator_

    # CatBoost (Optuna)
    best_cb, cb_params, cb_cv_rmse, cb_backend = _optimize_catboost_optuna(pp, gkf)

    pd.DataFrame(rf_search.cv_results_)[["mean_test_score", "std_test_score", "params"]].sort_values("mean_test_score", ascending=False).to_csv(TABLES_DIR / "rf_tuning_trials.csv", index=False)
    pd.DataFrame(xgb_search.cv_results_)[["mean_test_score", "std_test_score", "params"]].sort_values("mean_test_score", ascending=False).to_csv(TABLES_DIR / "xgb_tuning_trials.csv", index=False)
    rf_depth_df.to_csv(TABLES_DIR / "rf_depth_sensitivity.csv", index=False)
    xgb_depth_df.to_csv(TABLES_DIR / "xgb_depth_sensitivity.csv", index=False)
    _plot_tree_optimization(rf_depth_df, xgb_depth_df, rf_search.best_params_, xgb_search.best_params_)

    metrics_rows, test_preds = [], {}
    for name, mdl in [("RandomForest_Opt", best_rf), ("XGBoost_Opt", best_xgb), ("CatBoost_Opt", best_cb)]:
        r, tp = _evaluate_all_splits(name, mdl, pp.X_train, pp.y_train, pp.X_val, pp.y_val, pp.X_test, pp.y_test, n_feat)
        metrics_rows.extend(r)
        test_preds[name] = tp

    models = {"RandomForest": best_rf, "XGBoost": best_xgb, "CatBoost": best_cb}
    best_params = {
        "RandomForest": {k: (float(v) if isinstance(v, np.floating) else v) for k, v in rf_search.best_params_.items()},
        "XGBoost": {k: (float(v) if isinstance(v, np.floating) else v) for k, v in xgb_search.best_params_.items()},
        "CatBoost": cb_params,
    }
    diag = {
        "rf_best_cv_rmse": round(float(-rf_search.best_score_), 4),
        "xgb_best_cv_rmse": round(float(-xgb_search.best_score_), 4),
        "catboost_best_cv_rmse": cb_cv_rmse,
        "catboost_backend": cb_backend,
    }
    return models, metrics_rows, test_preds, best_params, diag


def run_all_ml_models(pp: PreprocessedData) -> MLModelsResult:
    """Tüm doğrusal ve ağaç tabanlı modelleri optimize edip sonuçları birleştirir."""
    lin_m, lin_r, lin_tp, lin_p, lin_d = optimize_linear_models(pp)
    tr_m, tr_r, tr_tp, tr_p, tr_d = optimize_tree_models(pp)
    return MLModelsResult(
        models={**lin_m, **tr_m},
        metrics_rows=lin_r + tr_r,
        test_preds={**lin_tp, **tr_tp},
        best_params={**lin_p, **tr_p},
        diagnostics={**lin_d, **tr_d},
    )


def evaluate_chronological_comparison(
    X_tr_chr: pd.DataFrame,
    y_tr_chr: np.ndarray,
    X_te_chr: pd.DataFrame,
    y_te_chr: np.ndarray,
    ml_res: MLModelsResult,
    day_grouped_test_df: pd.DataFrame,
) -> pd.DataFrame:
    """Tüm ML modellerini kronolojik %80/%20 bölmede yeniden eğitip gün-bazlı bölme ile kıyaslar."""
    from catboost import CatBoostRegressor

    n_feat = X_tr_chr.shape[1]
    candidates = {
        f"OLS_Tam_{n_feat}_Oznitelik": LinearRegression(),
        "Ridge_Regresyon_Opt": Ridge(alpha=ml_res.best_params["Ridge"]["alpha"], random_state=RANDOM_STATE),
        "Lasso_Regresyon_Opt": Lasso(alpha=ml_res.best_params["Lasso"]["alpha"], max_iter=15000, random_state=RANDOM_STATE),
        "RandomForest_Opt": RandomForestRegressor(**ml_res.best_params["RandomForest"], n_jobs=-1, random_state=RANDOM_STATE),
        "XGBoost_Opt": XGBRegressor(**ml_res.best_params["XGBoost"], random_state=RANDOM_STATE, n_jobs=-1),
        "CatBoost_Opt": CatBoostRegressor(**ml_res.best_params["CatBoost"], random_seed=RANDOM_STATE, verbose=0),
    }

    rows = []
    for mname, mdl in candidates.items():
        mdl.fit(X_tr_chr, y_tr_chr)
        chr_m = compute_regression_metrics(y_te_chr, mdl.predict(X_te_chr), n_feat)
        dg_row = day_grouped_test_df[day_grouped_test_df["Model"] == mname]
        dg_rmse = float(dg_row["RMSE"].iloc[0]) if not dg_row.empty else float("nan")
        dg_r2 = float(dg_row["R2"].iloc[0]) if not dg_row.empty else float("nan")
        rows.append({
            "Model": mname,
            "GunBazli_Test_RMSE": round(dg_rmse, 4),
            "GunBazli_Test_R2": round(dg_r2, 4),
            "Kronolojik_Test_RMSE": round(chr_m["RMSE"], 4),
            "Kronolojik_Test_R2": round(chr_m["R2"], 4),
            "RMSE_Farki_Krono_Eksi_Gun": round(chr_m["RMSE"] - dg_rmse, 4),
        })

    comp_df = pd.DataFrame(rows).sort_values("GunBazli_Test_RMSE").reset_index(drop=True)
    comp_df.to_csv(TABLES_DIR / "rastgele_vs_kronolojik.csv", index=False)
    return comp_df


def _plot_linear_optimization(
    ridge_df: pd.DataFrame, best_ridge_a: float, ridge_coefs: np.ndarray,
    lasso_df: pd.DataFrame, best_lasso_a: float, lasso_coefs: np.ndarray,
    feature_names: list[str],
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes[0, 0].plot(ridge_df["alpha"], ridge_df["Train_RMSE"], label="Train RMSE", marker="o", markersize=3)
    axes[0, 0].plot(ridge_df["alpha"], ridge_df["Val_RMSE"], label="Validation RMSE", marker="s", markersize=3)
    axes[0, 0].axvline(best_ridge_a, color="red", linestyle="--", label=f"En İyi α = {best_ridge_a:.4g}")
    axes[0, 0].set_xscale("log")
    axes[0, 0].set_title("Ridge (L2) Alpha Optimizasyon Eğrisi", fontweight="bold")
    axes[0, 0].legend(fontsize=8)

    ax_l = axes[0, 1]
    ax_l.plot(lasso_df["alpha"], lasso_df["Train_RMSE"], label="Train RMSE", marker="o", markersize=3)
    ax_l.plot(lasso_df["alpha"], lasso_df["Val_RMSE"], label="Validation RMSE", marker="s", markersize=3)
    ax_l.axvline(best_lasso_a, color="red", linestyle="--", label=f"En İyi α = {best_lasso_a:.4g}")
    ax_l.set_xscale("log")
    ax_l.set_title("Lasso (L1) Alpha Optimizasyonu ve Özellik Seçimi", fontweight="bold")
    ax_l.legend(loc="upper left", fontsize=8)

    top_idx = np.argsort(np.max(np.abs(ridge_coefs), axis=0))[::-1][:8]
    for i in top_idx:
        axes[1, 0].plot(ridge_df["alpha"], ridge_coefs[:, i], label=feature_names[i], linewidth=1.6)
    axes[1, 0].axvline(best_ridge_a, color="red", linestyle="--")
    axes[1, 0].set_xscale("log")
    axes[1, 0].set_title("Ridge Katsayı Küçülme Yolu", fontweight="bold")
    axes[1, 0].legend(fontsize=7, ncol=2)

    for i in top_idx:
        axes[1, 1].plot(lasso_df["alpha"], lasso_coefs[:, i], label=feature_names[i], linewidth=1.6)
    axes[1, 1].axvline(best_lasso_a, color="red", linestyle="--")
    axes[1, 1].set_xscale("log")
    axes[1, 1].set_title("Lasso L1 Seyreltme Yolu", fontweight="bold")
    axes[1, 1].legend(fontsize=7, ncol=2)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "05_ridge_lasso_optimization.png", dpi=180, bbox_inches="tight")
    plt.close()


def _plot_tree_optimization(rf_depth_df: pd.DataFrame, xgb_depth_df: pd.DataFrame, rf_best: dict, xgb_best: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    axes[0].plot(rf_depth_df["depth_num"], rf_depth_df["Train_RMSE"], marker="o", label="Train RMSE")
    axes[0].plot(rf_depth_df["depth_num"], rf_depth_df["Val_RMSE"], marker="s", label="Validation RMSE")
    axes[0].set_xticks(rf_depth_df["depth_num"])
    axes[0].set_xticklabels(rf_depth_df["max_depth"])
    axes[0].set_title(f"Random Forest Derinlik Ablasyonu (CV max_depth={rf_best['max_depth']})", fontweight="bold")
    axes[0].set_ylabel("RMSE [mg/m³]")
    axes[0].legend()

    axes[1].plot(xgb_depth_df["max_depth"], xgb_depth_df["Train_RMSE"], marker="o", label="Train RMSE")
    axes[1].plot(xgb_depth_df["max_depth"], xgb_depth_df["Val_RMSE"], marker="s", label="Validation RMSE")
    axes[1].axvline(xgb_best["max_depth"], color="red", linestyle="--", label=f"CV depth={xgb_best['max_depth']}")
    axes[1].set_title(f"XGBoost Derinlik Ablasyonu (CV lr={xgb_best['learning_rate']})", fontweight="bold")
    axes[1].set_ylabel("RMSE [mg/m³]")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "06_tree_models_optimization.png", dpi=180, bbox_inches="tight")
    plt.close()
