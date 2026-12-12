"""AirQualityUCI Tabular Regresyon (Hedef: CO(GT)) Ana Çalıştırıcı Betiği."""

from __future__ import annotations

import json
import sys
from pathlib import Path
import pandas as pd

from src.config import OUTPUT_DIR, PLOTS_DIR, RANDOM_STATE, TABLES_DIR
from src.data_loader import split_chronological_80_20, split_day_grouped
from src.preprocessing import preprocess_pair_with_config, run_preprocessing
from src.models_ml import evaluate_chronological_comparison, run_all_ml_models
from src.models_ann import run_ann_optimization
from src.metrics import (
    compute_bootstrap_test_ci,
    save_mape_warning_note,
    save_val_test_distribution_table,
)
from src.explainability import run_explainability_and_comparison
from src.error_analysis import run_error_analysis

ACTIVE_PLOT_FILES: set[str] = {
    "01_eda_missing_and_corr.png",
    "02_imputation_benchmark.png",
    "03_preprocessing_ablation.png",
    "04_skewness_and_vif.png",
    "05_ridge_lasso_optimization.png",
    "06_tree_models_optimization.png",
    "07_ann_neuron_ablation.png",
    "08_model_comparison_and_residuals.png",
    "09a_shap_summary_xgboost.png",
    "09b_shap_summary_randomforest.png",
    "09c_shap_summary_catboost.png",
    "09d_shap_bar_ann.png",
    "10_permutation_importance_all_models.png",
    "11_driver_intersection_and_spearman.png",
    "12_residual_analysis.png",
    "13_hourly_and_quantile_mae.png",
}


class _TeeStream:
    """Standart çıktıyı hem terminale hem outputs/run_log.txt dosyasına yazar."""

    def __init__(self, log_path: Path) -> None:
        self.terminal = sys.stdout
        self.log_file = log_path.open("w", encoding="utf-8")

    def write(self, message: str) -> None:
        self.terminal.write(message)
        self.log_file.write(message)

    def flush(self) -> None:
        self.terminal.flush()
        self.log_file.flush()

    def close(self) -> None:
        self.log_file.close()


def _cleanup_stale_plots() -> list[str]:
    """outputs/plots/ içinde artık kullanılmayan eski grafik dosyalarını listeler ve siler."""
    if not PLOTS_DIR.exists():
        return []
    stale = sorted([p for p in PLOTS_DIR.glob("*.png") if p.name not in ACTIVE_PLOT_FILES], key=lambda x: x.name)
    stale_names = [p.name for p in stale]
    if stale_names:
        print(f"      Silinecek eski grafik dosyaları: {stale_names}")
        for p in stale:
            p.unlink()
    return stale_names


def main() -> None:
    """Tüm veri yükleme, ön işleme ablasyonu, modelleme, hata analizi ve açıklanabilirlik akışını çalıştırır."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    tee = _TeeStream(OUTPUT_DIR / "run_log.txt")
    sys.stdout = tee
    try:
        print(f"[1/7] Veri yükleniyor ve gün bazlı bölme yapılıyor (RANDOM_STATE={RANDOM_STATE})...")
        split = split_day_grouped()
        print(f"      Split boyutları: {split.raw_summary['split_sizes']}")

        print("[2/7] Ön işleme ablasyonu (GroupKFold CV) ve seçilen hattın fit edilmesi...")
        pp = run_preprocessing(split, save_artifacts=True)
        ab_dec = pp.diagnostics["ablation_decision"]
        print(f"      Seçilen İmputer: {pp.diagnostics['selected_imputer']}")
        print(f"      Seçilen Ön İşleme Varyantı: {ab_dec['selected_variant']} (CV RMSE={ab_dec['best_mean_cv_rmse']})")

        print("[3/7] OLS / Ridge / Lasso / RF / XGBoost / CatBoost (Optuna) optimize ediliyor...")
        ml_res = run_all_ml_models(pp)

        print("[4/7] PyTorch ANN 5-tohumlu 1-SE mimari ablasyonu, 3-tohum HP taraması ve 5-tohum final eğitim...")
        ann_res = run_ann_optimization(pp)
        print(f"      1-SE Seçilen ANN: {ann_res.best_config['architecture_name']} ({ann_res.best_config['n_params']} param)")

        all_metrics_df = pd.DataFrame(ml_res.metrics_rows + ann_res.metrics_rows)
        for col in ["RMSE", "MAE", "MAPE_pct", "R2", "Adjusted_R2", "RMSE_Std", "MAE_Std", "MAPE_Std", "R2_Std", "Adjusted_R2_Std"]:
            if col in all_metrics_df.columns:
                all_metrics_df[col] = all_metrics_df[col].round(4)

        train_r2_map = all_metrics_df[all_metrics_df["Split"] == "Train"].set_index("Model")["R2"].to_dict()
        test_r2_map = all_metrics_df[all_metrics_df["Split"] == "Test"].set_index("Model")["R2"].to_dict()
        val_rmse_map = all_metrics_df[all_metrics_df["Split"] == "Validation"].set_index("Model")["RMSE"].to_dict()
        test_rmse_map = all_metrics_df[all_metrics_df["Split"] == "Test"].set_index("Model")["RMSE"].to_dict()

        all_metrics_df["Train_Test_R2_Farki"] = all_metrics_df["Model"].map(
            lambda m: round(float(train_r2_map[m] - test_r2_map[m]), 4)
        )
        all_metrics_df["Val_Test_RMSE_Farki"] = all_metrics_df["Model"].map(
            lambda m: round(float(test_rmse_map[m] - val_rmse_map[m]), 4)
        )
        all_metrics_df.to_csv(TABLES_DIR / "model_comparison_metrics.csv", index=False)

        print("[5/7] Val/Test dağılımı, Bootstrap %95 CI, MAPE uyarısı ve Kronolojik %80/%20 kıyaslaması...")
        all_test_preds = {
            **ml_res.test_preds,
            "PyTorch_ANN_Opt_seed42": ann_res.test_pred_seed42,
            "PyTorch_ANN_Opt_5seed_Ort": ann_res.test_pred_5seed_mean,
        }
        mape_info = save_mape_warning_note(pp.y_test, all_test_preds)
        save_val_test_distribution_table(pp.y_val, split.dt_val, pp.y_test, split.dt_test)
        boot_ci_df, boot_diff_ci = compute_bootstrap_test_ci(pp.y_test, all_test_preds, n_bootstrap=1000)

        chr_split = split_chronological_80_20()
        X_tr_chr, X_te_chr = preprocess_pair_with_config(
            chr_split.X_train,
            chr_split.X_test,
            pp.diagnostics["selected_imputer"],
            ab_dec["selected_winsor"],
            ab_dec["selected_transform"],
        )
        day_test_df = all_metrics_df[all_metrics_df["Split"] == "Test"]
        chrono_comp_df = evaluate_chronological_comparison(
            X_tr_chr,
            chr_split.y_train.to_numpy(dtype=float),
            X_te_chr,
            chr_split.y_test.to_numpy(dtype=float),
            ml_res,
            day_test_df,
        )

        print("[6/7] Hata analizi modülü (artıklar, en kötü 10, saatlik ve kantil MAE) çalıştırılıyor...")
        err_summary = run_error_analysis(split, all_test_preds, primary_model="XGBoost_Opt")

        print("[7/7] SHAP, Permutation Importance, Spearman korelasyonu ve eski grafik temizliği...")
        exp_res = run_explainability_and_comparison(pp, ml_res, ann_res, all_metrics_df)
        _cleanup_stale_plots()

        bulgular = {
            "random_state": RANDOM_STATE,
            "veri_ozeti": split.raw_summary,
            "on_isleme": {
                "selected_imputer": pp.diagnostics["selected_imputer"],
                "ablation_decision": ab_dec,
                "vif_total_features": pp.diagnostics["vif_total_features"],
                "vif_dropped_count": pp.diagnostics["vif_dropped_count"],
                "vif_remaining_count": pp.diagnostics["vif_remaining_count"],
                "vif_dropped_features": [d["Dropped_Feature"] for d in pp.diagnostics["vif_dropped_log"]],
            },
            "modeller": {
                "best_params_ml": ml_res.best_params,
                "ml_diagnostics": ml_res.diagnostics,
                "best_config_ann": ann_res.best_config,
                "test_metrics": day_test_df.sort_values("RMSE").to_dict(orient="records"),
                "bootstrap_test_ci": boot_ci_df.to_dict(orient="records"),
                "bootstrap_top2_diff_ci": boot_diff_ci,
                "chronological_vs_day_grouped": chrono_comp_df.to_dict(orient="records"),
                "mape_warning": mape_info,
            },
            "hata_analizi": err_summary,
            "aciklanabilirlik": {
                "top5_intersections": exp_res.top5_intersections,
                "consensus_top5": exp_res.consensus_df[["Feature", "Ortalama_Pay", "Ortalama_Sira", "En_Iyi_5_Sayisi"]]
                .head(5)
                .to_dict(orient="records"),
            },
        }
        (OUTPUT_DIR / "bulgular.json").write_text(
            json.dumps(bulgular, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("\nTamamlandı. Çıktılar outputs/tables/, outputs/plots/ ve outputs/bulgular.json altında.")
    finally:
        sys.stdout = tee.terminal
        tee.close()


if __name__ == "__main__":
    main()
