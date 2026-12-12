"""Eğitim kümesi üzerinde fit edilen ML tabanlı ön işleme ve sistematik ön işleme ablasyonu.

Adımlar:
1. Eksik Veri Atama Kıyaslaması & Regression Learner Imputer (ExtraTrees)
2. GroupKFold CV ile Ön İşleme Ablasyonu (Ham vs Winsor %1-%99 vs 3xIQR vs Yeo-Johnson vs log1p vs Box-Cox)
3. Seçilen en iyi ön işleme hattının Train-only fit edilmesi
4. Çoklu Doğrusal Bağlantı (VIF) Teşhisi
5. Birim Farkını Giderme (RobustScaler)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.ensemble import ExtraTreesRegressor, IsolationForest, RandomForestRegressor
from sklearn.linear_model import BayesianRidge, LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import PowerTransformer, RobustScaler
from sklearn.metrics import mean_squared_error, r2_score

from src.config import (
    ISOLATION_CONTAMINATION,
    PHYSICAL_FEATURES,
    PLOTS_DIR,
    RANDOM_STATE,
    SKEW_THRESHOLD,
    TABLES_DIR,
    WINSOR_LOWER_Q,
    WINSOR_UPPER_Q,
)
from src.data_loader import DatasetSplit

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


@dataclass
class PreprocessedData:
    """Ön işlenmiş veri matrisleri ve istatistiksel teşhis raporları."""

    X_train: pd.DataFrame
    y_train: np.ndarray
    groups_train: np.ndarray
    X_val: pd.DataFrame
    y_val: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    feature_names: list[str]
    vif_reduced_features: list[str]
    diagnostics: dict


def compute_vif_table(df: pd.DataFrame) -> pd.DataFrame:
    """Her öznitelik için Variance Inflation Factor (VIF) değerini hesaplar."""
    X = df.to_numpy(dtype=float)
    cols = list(df.columns)
    vif_rows = []
    lr = LinearRegression()
    for i, col in enumerate(cols):
        y_col = X[:, i]
        X_other = np.delete(X, i, axis=1)
        lr.fit(X_other, y_col)
        r2 = lr.score(X_other, y_col)
        vif = float("inf") if r2 >= 0.999999 else float(1.0 / (1.0 - r2))
        vif_rows.append({"Feature": col, "VIF": round(vif, 3), "R2_other": round(r2, 4)})
    return pd.DataFrame(vif_rows).sort_values("VIF", ascending=False).reset_index(drop=True)


def iterative_vif_selection(df: pd.DataFrame, threshold: float = 10.0) -> tuple[list[str], list[dict]]:
    """VIF > threshold olan en yüksek doğrusal bağımlı fiziksel özniteliği iteratif olarak belirler."""
    remaining = list(df.columns)
    dropped_log: list[dict] = []
    while True:
        vif_df = compute_vif_table(df[remaining])
        phys_vif = vif_df[vif_df["Feature"].isin(PHYSICAL_FEATURES)]
        if phys_vif.empty:
            break
        top_row = phys_vif.iloc[0]
        if top_row["VIF"] <= threshold:
            break
        feat_to_drop = str(top_row["Feature"])
        dropped_log.append({"Dropped_Feature": feat_to_drop, "VIF_at_Drop": float(top_row["VIF"])})
        remaining.remove(feat_to_drop)
    return remaining, dropped_log


def benchmark_imputation_methods(X_train_raw: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Klasik ortalama/medyan vs ML Regression Learner atamalarını kıyaslar."""
    complete_df = X_train_raw.dropna().copy()
    rng = np.random.RandomState(RANDOM_STATE)

    eval_cols = ["PT08.S1(CO)", "C6H6(GT)", "NOx(GT)", "NO2(GT)", "T"]
    X_masked = complete_df.copy()
    masks: dict[str, np.ndarray] = {}
    for col in eval_cols:
        mask = rng.rand(len(complete_df)) < 0.15
        masks[col] = mask
        X_masked.loc[mask, col] = np.nan

    candidates = {
        "Klasik_Ortalama (Mean)": SimpleImputer(strategy="mean"),
        "Klasik_Medyan (Median)": SimpleImputer(strategy="median"),
        "ML_Lineer (BayesianRidge)": IterativeImputer(
            estimator=BayesianRidge(), max_iter=25, tol=1e-3, random_state=RANDOM_STATE
        ),
        "ML_RegLearner (RandomForest)": IterativeImputer(
            estimator=RandomForestRegressor(
                n_estimators=40, max_depth=12, min_samples_leaf=3, n_jobs=-1, random_state=RANDOM_STATE
            ),
            max_iter=20,
            tol=1e-3,
            random_state=RANDOM_STATE,
        ),
        "ML_RegLearner (ExtraTrees)": IterativeImputer(
            estimator=ExtraTreesRegressor(
                n_estimators=50, max_depth=14, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE
            ),
            max_iter=20,
            tol=1e-3,
            random_state=RANDOM_STATE,
        ),
    }

    records = []
    col_indices = {c: list(complete_df.columns).index(c) for c in eval_cols}

    for name, imputer in candidates.items():
        imputed_arr = imputer.fit_transform(X_masked)
        norm_rmses, r2s = [], []
        per_col = {}
        for col in eval_cols:
            mask = masks[col]
            y_true = complete_df.loc[mask, col].to_numpy(dtype=float)
            y_pred = imputed_arr[mask, col_indices[col]]
            rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
            nrmse = rmse / float(np.std(y_true))
            r2 = float(r2_score(y_true, y_pred))
            norm_rmses.append(nrmse)
            r2s.append(r2)
            per_col[f"{col}_RMSE"] = round(rmse, 4)
            per_col[f"{col}_R2"] = round(r2, 4)

        row = {
            "Method": name,
            "Mean_NRMSE": round(float(np.mean(norm_rmses)), 4),
            "Mean_R2": round(float(np.mean(r2s)), 4),
        }
        row.update(per_col)
        records.append(row)

    bench_df = pd.DataFrame(records).sort_values("Mean_NRMSE").reset_index(drop=True)
    return bench_df, str(bench_df.iloc[0]["Method"])


def build_regression_imputer(best_method_name: str) -> IterativeImputer:
    """Seçilen ML Regression Learner tabanlı IterativeImputer nesnesini döndürür."""
    if "RandomForest" in best_method_name:
        est = RandomForestRegressor(
            n_estimators=60, max_depth=14, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE
        )
    elif "BayesianRidge" in best_method_name:
        est = BayesianRidge()
    else:
        est = ExtraTreesRegressor(
            n_estimators=60, max_depth=14, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE
        )
    return IterativeImputer(estimator=est, max_iter=25, tol=1e-3, random_state=RANDOM_STATE)


def _fit_transform_variant(
    X_tr: pd.DataFrame,
    X_others: list[pd.DataFrame],
    winsor_mode: str,
    transform_mode: str,
) -> tuple[pd.DataFrame, list[pd.DataFrame], dict]:
    """Tek bir ön işleme varyantını yalnızca X_tr üzerinde fit edip diğerlerine uygular."""
    tr = X_tr.copy()
    others = [o.copy() for o in X_others]

    # Winsorization
    if winsor_mode == "q01_99":
        lo = tr[PHYSICAL_FEATURES].quantile(WINSOR_LOWER_Q)
        hi = tr[PHYSICAL_FEATURES].quantile(WINSOR_UPPER_Q)
        for col in PHYSICAL_FEATURES:
            tr[col] = tr[col].clip(float(lo[col]), float(hi[col]))
            for o in others:
                o[col] = o[col].clip(float(lo[col]), float(hi[col]))
    elif winsor_mode == "iqr3":
        for col in PHYSICAL_FEATURES:
            q1 = float(tr[col].quantile(0.25))
            q3 = float(tr[col].quantile(0.75))
            iqr = q3 - q1
            lo, hi = q1 - 3.0 * iqr, q3 + 3.0 * iqr
            tr[col] = tr[col].clip(lo, hi)
            for o in others:
                o[col] = o[col].clip(lo, hi)

    # Çarpıklık dönüşümü
    skew_before = tr[PHYSICAL_FEATURES].skew().round(4).to_dict()
    skewed_cols = [c for c, sk in skew_before.items() if abs(sk) > SKEW_THRESHOLD]
    lambdas: dict[str, float] = {}

    if transform_mode == "yeo_johnson" and skewed_cols:
        pt = PowerTransformer(method="yeo-johnson", standardize=False)
        tr[skewed_cols] = pt.fit_transform(tr[skewed_cols])
        for o in others:
            o[skewed_cols] = pt.transform(o[skewed_cols])
        lambdas = {c: round(float(l), 4) for c, l in zip(skewed_cols, pt.lambdas_)}
    elif transform_mode == "log1p":
        pos_skewed = [c for c in skewed_cols if float(tr[c].min()) > 0.0]
        for col in pos_skewed:
            tr[col] = np.log1p(tr[col])
            for o in others:
                o[col] = np.log1p(np.maximum(o[col], 0.0))
    elif transform_mode == "box_cox":
        pos_skewed = [c for c in skewed_cols if float(tr[c].min()) > 0.0]
        if pos_skewed:
            pt = PowerTransformer(method="box-cox", standardize=False)
            tr[pos_skewed] = pt.fit_transform(tr[pos_skewed])
            for o in others:
                o[pos_skewed] = pt.transform(np.maximum(o[pos_skewed], 1e-6))
            lambdas = {c: round(float(l), 4) for c, l in zip(pos_skewed, pt.lambdas_)}

    skew_after = tr[PHYSICAL_FEATURES].skew().round(4).to_dict()

    # RobustScaler
    scaler = RobustScaler()
    cols = list(tr.columns)
    tr_sc = pd.DataFrame(scaler.fit_transform(tr), columns=cols, index=tr.index)
    others_sc = [pd.DataFrame(scaler.transform(o), columns=cols, index=o.index) for o in others]

    info = {
        "skew_before": skew_before,
        "skew_after": skew_after,
        "skewed_cols": skewed_cols,
        "lambdas": lambdas,
    }
    return tr_sc, others_sc, info


def run_preprocessing_ablation(
    X_tr_imp: pd.DataFrame,
    y_train: np.ndarray,
    groups_train: np.ndarray,
) -> tuple[pd.DataFrame, str, dict]:
    """Eğitim setinde GroupKFold (5-kat) ile 6 ön işleme varyantını Ridge + RF + MLP ile kıyaslar."""
    gkf = GroupKFold(n_splits=5)

    # Adım 1: Winsor varyantlarını kıyasla (a, b, c)
    winsor_variants = [
        ("a_Ham_RobustScaler", "none", "none"),
        ("b_Winsor_q01_99", "q01_99", "none"),
        ("c_Winsor_3xIQR", "iqr3", "none"),
    ]

    def _eval_variant(w_mode: str, t_mode: str) -> dict:
        ridge_r2, ridge_rmse = [], []
        rf_r2, rf_rmse = [], []
        mlp_r2, mlp_rmse = [], []
        for tr_idx, va_idx in gkf.split(X_tr_imp, y_train, groups=groups_train):
            X_f_tr = X_tr_imp.iloc[tr_idx]
            X_f_va = X_tr_imp.iloc[va_idx]
            y_f_tr, y_f_va = y_train[tr_idx], y_train[va_idx]

            X_f_tr_p, [X_f_va_p], _ = _fit_transform_variant(X_f_tr, [X_f_va], w_mode, t_mode)

            m_ridge = Ridge(alpha=1.0, random_state=RANDOM_STATE).fit(X_f_tr_p, y_f_tr)
            p_r = m_ridge.predict(X_f_va_p)
            ridge_rmse.append(float(np.sqrt(mean_squared_error(y_f_va, p_r))))
            ridge_r2.append(float(r2_score(y_f_va, p_r)))

            m_rf = RandomForestRegressor(
                n_estimators=80, max_depth=12, min_samples_leaf=3, n_jobs=-1, random_state=RANDOM_STATE
            ).fit(X_f_tr_p, y_f_tr)
            p_rf = m_rf.predict(X_f_va_p)
            rf_rmse.append(float(np.sqrt(mean_squared_error(y_f_va, p_rf))))
            rf_r2.append(float(r2_score(y_f_va, p_rf)))

            m_mlp = MLPRegressor(
                hidden_layer_sizes=(32, 16), max_iter=120, early_stopping=True, random_state=RANDOM_STATE
            ).fit(X_f_tr_p, y_f_tr)
            p_m = m_mlp.predict(X_f_va_p)
            mlp_rmse.append(float(np.sqrt(mean_squared_error(y_f_va, p_m))))
            mlp_r2.append(float(r2_score(y_f_va, p_m)))

        mean_rmse = float(np.mean([np.mean(ridge_rmse), np.mean(rf_rmse), np.mean(mlp_rmse)]))
        mean_r2 = float(np.mean([np.mean(ridge_r2), np.mean(rf_r2), np.mean(mlp_r2)]))
        return {
            "Ridge_RMSE": round(float(np.mean(ridge_rmse)), 4),
            "Ridge_R2": round(float(np.mean(ridge_r2)), 4),
            "RF_RMSE": round(float(np.mean(rf_rmse)), 4),
            "RF_R2": round(float(np.mean(rf_r2)), 4),
            "MLP_RMSE": round(float(np.mean(mlp_rmse)), 4),
            "MLP_R2": round(float(np.mean(mlp_r2)), 4),
            "Ortalama_RMSE": round(mean_rmse, 4),
            "Ortalama_R2": round(mean_r2, 4),
        }

    records = []
    for vname, wm, tm in winsor_variants:
        res = _eval_variant(wm, tm)
        records.append({"Varyant": vname, "Winsor": wm, "Donusum": tm, **res})

    winsor_df = pd.DataFrame(records)
    best_winsor_row = winsor_df.loc[winsor_df["Ortalama_RMSE"].idxmin()]
    best_winsor_mode = str(best_winsor_row["Winsor"])

    # Adım 2: En iyi winsor üzerinde dönüşüm varyantlarını kıyasla (d, e, f)
    transform_variants = [
        (f"d_{best_winsor_mode}_YeoJohnson", best_winsor_mode, "yeo_johnson"),
        (f"e_{best_winsor_mode}_Log1p", best_winsor_mode, "log1p"),
        (f"f_{best_winsor_mode}_BoxCox", best_winsor_mode, "box_cox"),
    ]
    for vname, wm, tm in transform_variants:
        res = _eval_variant(wm, tm)
        records.append({"Varyant": vname, "Winsor": wm, "Donusum": tm, **res})

    ablation_df = pd.DataFrame(records).sort_values("Ortalama_RMSE").reset_index(drop=True)
    ablation_df.to_csv(TABLES_DIR / "preprocessing_ablation.csv", index=False)

    best_row = ablation_df.iloc[0]
    best_variant_name = str(best_row["Varyant"])
    decision = {
        "selected_variant": best_variant_name,
        "selected_winsor": str(best_row["Winsor"]),
        "selected_transform": str(best_row["Donusum"]),
        "best_mean_cv_rmse": float(best_row["Ortalama_RMSE"]),
        "best_mean_cv_r2": float(best_row["Ortalama_R2"]),
        "baseline_ham_rmse": float(ablation_df.loc[ablation_df["Varyant"] == "a_Ham_RobustScaler", "Ortalama_RMSE"].iloc[0]),
    }
    return ablation_df, best_variant_name, decision


def run_preprocessing(split: DatasetSplit, save_artifacts: bool = True) -> PreprocessedData:
    """Eğitim kümesinde fit edilen tam ön işleme boru hattını çalıştırır."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    feature_names = list(split.X_train.columns)

    # 1. Eksik veri atama kıyaslaması ve fit
    imp_bench_df, best_imp_name = benchmark_imputation_methods(split.X_train)
    imputer = build_regression_imputer(best_imp_name)
    X_tr_imp = pd.DataFrame(imputer.fit_transform(split.X_train), columns=feature_names, index=split.X_train.index)
    X_va_imp = pd.DataFrame(imputer.transform(split.X_val), columns=feature_names, index=split.X_val.index)
    X_te_imp = pd.DataFrame(imputer.transform(split.X_test), columns=feature_names, index=split.X_test.index)

    # 2. Aykırı değer tespiti (IsolationForest)
    iso = IsolationForest(contamination=ISOLATION_CONTAMINATION, random_state=RANDOM_STATE)
    iso.fit(X_tr_imp[PHYSICAL_FEATURES])
    iso_counts = {
        "train": int((iso.predict(X_tr_imp[PHYSICAL_FEATURES]) == -1).sum()),
        "val": int((iso.predict(X_va_imp[PHYSICAL_FEATURES]) == -1).sum()),
        "test": int((iso.predict(X_te_imp[PHYSICAL_FEATURES]) == -1).sum()),
    }

    # 3. Ön işleme ablasyonu (GroupKFold CV) -> en iyi varyantı seç
    ablation_df, best_variant_name, ablation_decision = run_preprocessing_ablation(
        X_tr_imp, split.y_train.to_numpy(dtype=float), split.groups_train
    )

    # 4. Seçilen en iyi varyantı yalnızca Train üzerinde fit edip Val/Test'e uygula
    X_train_scaled, [X_val_scaled, X_test_scaled], trans_info = _fit_transform_variant(
        X_tr_imp,
        [X_va_imp, X_te_imp],
        ablation_decision["selected_winsor"],
        ablation_decision["selected_transform"],
    )

    # 5. VIF teşhisi (Train üzerinde)
    vif_before_df = compute_vif_table(X_train_scaled)
    vif_reduced_cols, vif_dropped_log = iterative_vif_selection(X_train_scaled, threshold=10.0)
    vif_after_df = compute_vif_table(X_train_scaled[vif_reduced_cols])

    diagnostics = {
        "imputation_benchmark": imp_bench_df,
        "selected_imputer": best_imp_name,
        "isolation_forest_outliers": iso_counts,
        "ablation_df": ablation_df,
        "ablation_decision": ablation_decision,
        "skew_before": trans_info["skew_before"],
        "skew_after": trans_info["skew_after"],
        "skewed_cols_transformed": trans_info["skewed_cols"],
        "transform_lambdas": trans_info["lambdas"],
        "vif_before": vif_before_df,
        "vif_dropped_log": vif_dropped_log,
        "vif_after": vif_after_df,
        "vif_total_features": len(feature_names),
        "vif_dropped_count": len(vif_dropped_log),
        "vif_remaining_count": len(vif_reduced_cols),
    }

    if save_artifacts:
        imp_bench_df.to_csv(TABLES_DIR / "imputation_benchmark.csv", index=False)
        vif_before_df.to_csv(TABLES_DIR / "vif_before.csv", index=False)
        vif_after_df.to_csv(TABLES_DIR / "vif_after.csv", index=False)
        _save_preprocessing_plots(
            split, X_tr_imp, imp_bench_df, ablation_df,
            trans_info["skew_before"], trans_info["skew_after"], vif_before_df
        )

    return PreprocessedData(
        X_train=X_train_scaled,
        y_train=split.y_train.to_numpy(dtype=float),
        groups_train=split.groups_train,
        X_val=X_val_scaled,
        y_val=split.y_val.to_numpy(dtype=float),
        X_test=X_test_scaled,
        y_test=split.y_test.to_numpy(dtype=float),
        feature_names=feature_names,
        vif_reduced_features=vif_reduced_cols,
        diagnostics=diagnostics,
    )


def preprocess_pair_with_config(
    X_tr: pd.DataFrame,
    X_te: pd.DataFrame,
    imputer_name: str,
    winsor_mode: str,
    transform_mode: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Kronolojik kıyaslama için aynı imputer + ön işleme yapılandırmasını uygular."""
    cols = list(X_tr.columns)
    imp = build_regression_imputer(imputer_name)
    tr_imp = pd.DataFrame(imp.fit_transform(X_tr), columns=cols, index=X_tr.index)
    te_imp = pd.DataFrame(imp.transform(X_te), columns=cols, index=X_te.index)
    tr_sc, [te_sc], _ = _fit_transform_variant(tr_imp, [te_imp], winsor_mode, transform_mode)
    return tr_sc, te_sc


def _save_preprocessing_plots(
    split: DatasetSplit,
    X_tr_imp: pd.DataFrame,
    imp_bench_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    skew_before: dict[str, float],
    skew_after: dict[str, float],
    vif_before_df: pd.DataFrame,
) -> None:
    """Ön işleme aşamalarının görsellerini üretir."""
    sns.set_theme(style="whitegrid", context="notebook")

    # 1. EDA: Eksik oranları + CO(GT) dağılımı + Korelasyon
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
    miss = pd.Series(split.raw_summary["missing_rates_raw_pct"]).sort_values(ascending=True)
    colors = ["#d62728" if v > 80 else "#1f77b4" for v in miss.values]
    miss.plot(kind="barh", ax=axes[0], color=colors)
    axes[0].set_title("Ham Veri Eksik Değer Oranları (%)", fontsize=11, fontweight="bold")
    axes[0].axvline(80, color="red", linestyle="--", linewidth=1)

    sns.histplot(split.y_train, kde=True, bins=35, ax=axes[1], color="#2ca02c")
    axes[1].set_title("Eğitim Seti Hedef Dağılımı: CO(GT)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("CO(GT) [mg/m³]")

    corr_df = pd.concat([split.y_train.rename("CO(GT)"), X_tr_imp[PHYSICAL_FEATURES]], axis=1).corr()
    sns.heatmap(corr_df, cmap="coolwarm", center=0, annot=False, ax=axes[2], cbar_kws={"shrink": 0.8})
    axes[2].set_title("Eğitim Seti Fiziksel Korelasyon Matrisi", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "01_eda_missing_and_corr.png", dpi=180, bbox_inches="tight")
    plt.close()

    # 2. Imputation Benchmark
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    palette = ["#d62728" if "Klasik" in m else "#1f77b4" for m in imp_bench_df["Method"]]
    sns.barplot(data=imp_bench_df, y="Method", x="Mean_NRMSE", palette=palette, ax=axes[0], hue="Method", legend=False)
    axes[0].set_title("Atama Hatası (Mean NRMSE - Düşük İyi)", fontweight="bold")
    sns.barplot(data=imp_bench_df, y="Method", x="Mean_R2", palette=palette, ax=axes[1], hue="Method", legend=False)
    axes[1].set_title("Atama Açıklayıcılığı (Mean R² - Yüksek İyi)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "02_imputation_benchmark.png", dpi=180, bbox_inches="tight")
    plt.close()

    # 3. Ön İşleme Ablasyonu (GroupKFold CV)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    sns.barplot(data=ablation_df, y="Varyant", x="Ortalama_RMSE", color="#1f77b4", ax=axes[0])
    axes[0].set_title("Ön İşleme Ablasyonu: Ortalama CV RMSE (Ridge+RF+MLP)", fontweight="bold")
    sns.barplot(data=ablation_df, y="Varyant", x="Ortalama_R2", color="#2ca02c", ax=axes[1])
    axes[1].set_xlim(max(0.5, ablation_df["Ortalama_R2"].min() - 0.05), 1.0)
    axes[1].set_title("Ön İşleme Ablasyonu: Ortalama CV R²", fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "03_preprocessing_ablation.png", dpi=180, bbox_inches="tight")
    plt.close()

    # 4. Çarpıklık & VIF
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    skew_df = pd.DataFrame({
        "Feature": list(skew_before.keys()),
        "Önce": [skew_before[k] for k in skew_before],
        "Sonra": [skew_after[k] for k in skew_before],
    }).melt(id_vars="Feature", var_name="Aşama", value_name="Çarpıklık")
    sns.barplot(data=skew_df, y="Feature", x="Çarpıklık", hue="Aşama", ax=axes[0])
    axes[0].set_title("Çarpıklık Dönüşümü Öncesi vs Sonrası", fontweight="bold")

    vif_plot = vif_before_df[vif_before_df["Feature"].isin(PHYSICAL_FEATURES)].copy()
    sns.barplot(data=vif_plot, y="Feature", x="VIF", color="#9467bd", ax=axes[1])
    axes[1].axvline(10.0, color="red", linestyle="--", linewidth=1.2, label="VIF=10")
    axes[1].set_xscale("log")
    axes[1].set_title("Çoklu Doğrusal Bağlantı (VIF - Log Ölçek)", fontweight="bold")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "04_skewness_and_vif.png", dpi=180, bbox_inches="tight")
    plt.close()
