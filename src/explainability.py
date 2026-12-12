"""SHAP, Permutation Importance, Spearman Sıra Korelasyonu ve Kesişim Analizi."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
import torch
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.inspection import permutation_importance

from src.config import PLOTS_DIR, RANDOM_STATE, TABLES_DIR
from src.preprocessing import PreprocessedData
from src.models_ml import MLModelsResult
from src.models_ann import ANNOptimizationResult

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


@dataclass
class ExplainabilityResult:
    """Tüm modellerin açıklanabilirlik, kesişim ve Spearman korelasyon çıktıları."""

    consensus_df: pd.DataFrame
    spearman_df: pd.DataFrame
    top5_intersections: dict


def _compute_ann_shap(
    ann_res: ANNOptimizationResult,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    max_eval: int = 300,
) -> np.ndarray:
    """PyTorch ANN için GradientExplainer (gerekirse PermutationExplainer) ile SHAP hesaplar."""
    rng = np.random.RandomState(RANDOM_STATE)
    bg_idx = rng.choice(len(X_train), size=min(150, len(X_train)), replace=False)
    eval_idx = np.arange(min(max_eval, len(X_test)))

    X_bg_df = X_train.iloc[bg_idx]
    X_eval_df = X_test.iloc[eval_idx]

    try:
        ann_res.best_model.eval()

        class _UnsqueezeModel(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, x):
                return self.inner(x).unsqueeze(-1)

        wrapped = _UnsqueezeModel(ann_res.best_model)
        bg_t = torch.tensor(X_bg_df.to_numpy(dtype=np.float32).copy())
        ev_t = torch.tensor(X_eval_df.to_numpy(dtype=np.float32).copy())
        explainer = shap.GradientExplainer(wrapped, bg_t)
        sv = explainer.shap_values(ev_t)
        sv_arr = np.asarray(sv)
        if sv_arr.ndim == 3:
            sv_arr = sv_arr[:, :, 0]
        return sv_arr
    except Exception:
        explainer = shap.PermutationExplainer(ann_res.best_wrapper.predict, X_bg_df)
        sv = explainer(X_eval_df.iloc[:150])
        return np.asarray(sv.values)


def run_explainability_and_comparison(
    pp: PreprocessedData,
    ml_res: MLModelsResult,
    ann_res: ANNOptimizationResult,
    metrics_df: pd.DataFrame,
) -> ExplainabilityResult:
    """Model karşılaştırma, SHAP beeswarm/bar, Permutation Importance, Spearman ve Kesişim üretir."""
    feature_names = pp.feature_names
    X_test = pp.X_test
    y_test = pp.y_test

    _plot_model_comparison_and_residuals(pp, ml_res, ann_res, metrics_df)

    xgb_model = ml_res.models["XGBoost"]
    rf_model = ml_res.models["RandomForest"]
    cb_model = ml_res.models["CatBoost"]
    ridge_model = ml_res.models["Ridge"]
    lasso_model = ml_res.models["Lasso"]

    # SHAP değerleri
    xgb_shap = np.asarray(shap.TreeExplainer(xgb_model).shap_values(X_test))

    rf_eval = X_test.iloc[::5]
    rf_shap = np.asarray(
        shap.TreeExplainer(rf_model, feature_perturbation="tree_path_dependent").shap_values(
            rf_eval, check_additivity=False
        )
    )

    cb_eval = X_test.iloc[::2]
    cb_shap = np.asarray(shap.TreeExplainer(cb_model).shap_values(cb_eval))

    ridge_shap = np.asarray(shap.LinearExplainer(ridge_model, pp.X_train).shap_values(X_test))
    ann_shap = _compute_ann_shap(ann_res, pp.X_train, X_test, max_eval=300)

    shap_mean_abs = {
        "XGBoost_SHAP": np.mean(np.abs(xgb_shap), axis=0),
        "RandomForest_SHAP": np.mean(np.abs(rf_shap), axis=0),
        "CatBoost_SHAP": np.mean(np.abs(cb_shap), axis=0),
        "Ridge_SHAP": np.mean(np.abs(ridge_shap), axis=0),
        "ANN_SHAP": np.mean(np.abs(ann_shap), axis=0),
    }

    # Ayrı Beeswarm grafikleri (alt-örneklemler birebir eşleştirilmiş!) + ANN bar
    _plot_shap_beeswarm(xgb_shap, X_test, feature_names, "XGBoost", "09a_shap_summary_xgboost.png")
    _plot_shap_beeswarm(rf_shap, rf_eval, feature_names, "Random Forest", "09b_shap_summary_randomforest.png")
    _plot_shap_beeswarm(cb_shap, cb_eval, feature_names, "CatBoost", "09c_shap_summary_catboost.png")

    plt.figure(figsize=(9, 5.5))
    ann_bar = pd.Series(shap_mean_abs["ANN_SHAP"], index=feature_names).sort_values(ascending=True).tail(12)
    ann_bar.plot(kind="barh", color="#d62728")
    plt.title("PyTorch ANN Ortalama |SHAP| Önemi (İlk 12)", fontweight="bold")
    plt.xlabel("Ortalama |SHAP Değeri|")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "09d_shap_bar_ann.png", dpi=180, bbox_inches="tight")
    plt.close()

    # Permutation Importance (Test setinde tüm modeller için)
    perm_targets = {
        "Ridge_Perm": ridge_model,
        "Lasso_Perm": lasso_model,
        "RandomForest_Perm": rf_model,
        "XGBoost_Perm": xgb_model,
        "CatBoost_Perm": cb_model,
        "ANN_Perm": ann_res.best_wrapper,
    }
    perm_tables: dict[str, pd.DataFrame] = {}
    perm_mean_imp: dict[str, np.ndarray] = {}
    for pname, model_obj in perm_targets.items():
        pi = permutation_importance(
            model_obj, X_test, y_test, scoring="neg_root_mean_squared_error",
            n_repeats=15, random_state=RANDOM_STATE, n_jobs=1,
        )
        perm_mean_imp[pname] = np.maximum(pi.importances_mean, 0.0)
        perm_tables[pname] = pd.DataFrame({
            "Feature": feature_names,
            "Importance_Mean": pi.importances_mean,
            "Importance_Std": pi.importances_std,
        }).sort_values("Importance_Mean", ascending=False).reset_index(drop=True)

    _plot_permutation_importance(perm_tables)

    # Kesişim analizi ve Spearman sıra korelasyonu
    combined_raw = {**shap_mean_abs, **perm_mean_imp}
    norm_dict, rank_dict, top5_sets = {}, {}, {}
    for method_name, vals in combined_raw.items():
        arr = np.asarray(vals, dtype=float)
        total = float(np.sum(arr))
        norm_dict[method_name] = arr / total if total > 0 else arr
        rank_dict[method_name] = pd.Series(arr).rank(ascending=False, method="min").to_numpy()
        top5_idx = np.argsort(arr)[::-1][:5]
        top5_sets[method_name] = {feature_names[i] for i in top5_idx}

    consensus_df = pd.DataFrame({"Feature": feature_names})
    for mname, nvals in norm_dict.items():
        consensus_df[mname] = np.round(nvals, 4)

    norm_matrix = np.column_stack(list(norm_dict.values()))
    rank_matrix = np.column_stack(list(rank_dict.values()))
    consensus_df["Ortalama_Pay"] = np.round(np.mean(norm_matrix, axis=1), 4)
    consensus_df["Ortalama_Sira"] = np.round(np.mean(rank_matrix, axis=1), 2)
    consensus_df["En_Iyi_5_Sayisi"] = [sum(1 for s in top5_sets.values() if f in s) for f in feature_names]
    consensus_df = consensus_df.sort_values("Ortalama_Pay", ascending=False).reset_index(drop=True)
    consensus_df.to_csv(TABLES_DIR / "feature_importance_consensus.csv", index=False)

    spearman_df = pd.DataFrame(norm_dict, index=feature_names).corr(method="spearman").round(4)
    spearman_df.to_csv(TABLES_DIR / "importance_spearman_corr.csv")

    core_shap_inter = (
        top5_sets["XGBoost_SHAP"]
        & top5_sets["RandomForest_SHAP"]
        & top5_sets["CatBoost_SHAP"]
        & top5_sets["ANN_SHAP"]
        & top5_sets["Ridge_SHAP"]
    )
    nonlinear_shap_inter = (
        top5_sets["XGBoost_SHAP"]
        & top5_sets["RandomForest_SHAP"]
        & top5_sets["CatBoost_SHAP"]
        & top5_sets["ANN_SHAP"]
    )

    top5_intersections = {
        "top5_per_method": {k: sorted(v) for k, v in top5_sets.items()},
        "core_all_5_families_shap_top5": sorted(core_shap_inter),
        "nonlinear_4_families_shap_top5": sorted(nonlinear_shap_inter),
        "consensus_top5": consensus_df["Feature"].head(5).tolist(),
    }

    _plot_intersection_and_spearman(consensus_df, spearman_df, list(combined_raw.keys()))

    return ExplainabilityResult(
        consensus_df=consensus_df,
        spearman_df=spearman_df,
        top5_intersections=top5_intersections,
    )


def _plot_shap_beeswarm(shap_vals: np.ndarray, X_eval: pd.DataFrame, feature_names: list[str], title_name: str, filename: str) -> None:
    plt.figure(figsize=(10, 6.2))
    shap.summary_plot(shap_vals, X_eval, feature_names=feature_names, max_display=12, show=False)
    plt.title(f"{title_name} SHAP Özet Grafiği (Beeswarm)", fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename, dpi=180, bbox_inches="tight")
    plt.close()


def _plot_model_comparison_and_residuals(pp: PreprocessedData, ml_res: MLModelsResult, ann_res: ANNOptimizationResult, metrics_df: pd.DataFrame) -> None:
    test_df = metrics_df[metrics_df["Split"] == "Test"].sort_values("RMSE").reset_index(drop=True)
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))

    x = np.arange(len(test_df))
    w = 0.38
    axes[0].barh(x - w / 2, test_df["RMSE"], height=w, label="RMSE", color="#1f77b4")
    axes[0].barh(x + w / 2, test_df["MAE"], height=w, label="MAE", color="#ff7f0e")
    axes[0].set_yticks(x)
    axes[0].set_yticklabels(test_df["Model"])
    axes[0].invert_yaxis()
    axes[0].set_title("Test Seti Hata (RMSE & MAE)", fontweight="bold", pad=26)
    axes[0].legend(bbox_to_anchor=(0.5, 1.01), loc="lower center", ncol=2, frameon=True)

    axes[1].barh(x - w / 2, test_df["R2"], height=w, label="R²", color="#2ca02c")
    axes[1].barh(x + w / 2, test_df["Adjusted_R2"], height=w, label="Adjusted R²", color="#9467bd")
    axes[1].set_yticks(x)
    axes[1].set_yticklabels(test_df["Model"])
    axes[1].invert_yaxis()
    axes[1].set_xlim(max(0.5, test_df["Adjusted_R2"].min() - 0.05), 1.0)
    axes[1].set_title("Test Seti R² & Adjusted R²", fontweight="bold", pad=26)
    axes[1].legend(bbox_to_anchor=(0.5, 1.01), loc="lower center", ncol=2, frameon=True)

    best_name = str(test_df.iloc[0]["Model"])
    pred_best = ml_res.test_preds.get(best_name, ann_res.test_pred_seed42)
    axes[2].scatter(pp.y_test, pred_best, alpha=0.45, s=16, color="#1f77b4", label=best_name)
    lims = [0, max(pp.y_test.max(), pred_best.max()) * 1.03]
    axes[2].plot(lims, lims, "k--", linewidth=1.2)
    axes[2].set_title(f"Gerçek vs Tahmin ({best_name})", fontweight="bold")
    axes[2].set_xlabel("Gerçek CO(GT) [mg/m³]")
    axes[2].set_ylabel("Tahmin [mg/m³]")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "08_model_comparison_and_residuals.png", dpi=180, bbox_inches="tight")
    plt.close()


def _plot_permutation_importance(perm_tables: dict[str, pd.DataFrame]) -> None:
    models_to_plot = ["XGBoost_Perm", "CatBoost_Perm", "RandomForest_Perm", "ANN_Perm"]
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    for ax, mname in zip(axes.flat, models_to_plot):
        df = perm_tables[mname].head(10).iloc[::-1]
        ax.barh(df["Feature"], df["Importance_Mean"], xerr=df["Importance_Std"], color="#2ca02c", alpha=0.85)
        ax.set_title(f"Permutation Importance (ΔRMSE): {mname}", fontweight="bold")
        ax.set_xlabel("RMSE Artışı")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "10_permutation_importance_all_models.png", dpi=180, bbox_inches="tight")
    plt.close()


def _plot_intersection_and_spearman(consensus_df: pd.DataFrame, spearman_df: pd.DataFrame, method_cols: list[str]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(18, 6.5))
    top12 = consensus_df.head(12).set_index("Feature")[method_cols]
    sns.heatmap(top12, annot=True, fmt=".2f", cmap="YlGnBu", ax=axes[0], cbar_kws={"shrink": 0.8})
    axes[0].set_title("Modeller Arası Normalize Öznitelik Önemi Kesişimi (İlk 12)", fontweight="bold")
    axes[0].tick_params(axis="x", rotation=35)

    sns.heatmap(spearman_df, annot=True, fmt=".2f", cmap="coolwarm", center=0.5, ax=axes[1], cbar_kws={"shrink": 0.8})
    axes[1].set_title("Yöntemler Arası Spearman Sıra Korelasyonu", fontweight="bold")
    axes[1].tick_params(axis="x", rotation=35)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "11_driver_intersection_and_spearman.png", dpi=180, bbox_inches="tight")
    plt.close()
