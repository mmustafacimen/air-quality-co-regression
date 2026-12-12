"""CSV tabloları, hata analizi çıktıları ve outputs/bulgular.json tutarlılık testleri."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"
TABLES_DIR = OUTPUT_DIR / "tables"
PLOTS_DIR = OUTPUT_DIR / "plots"


def test_required_outputs_exist() -> None:
    """Tüm zorunlu CSV, JSON, log ve grafik dosyalarının varlığını doğrular."""
    required_tables = [
        "veri_ozeti.csv",
        "imputation_benchmark.csv",
        "preprocessing_ablation.csv",
        "vif_before.csv",
        "vif_after.csv",
        "model_comparison_metrics.csv",
        "bootstrap_test_ci.csv",
        "rastgele_vs_kronolojik.csv",
        "val_test_dagilim_karsilastirmasi.csv",
        "mape_uyari_notu.csv",
        "ann_architecture_ablation.csv",
        "ann_hyperparam_ablation.csv",
        "ann_final_5seed.csv",
        "test_tahminleri.csv",
        "en_kotu_tahminler.csv",
        "saatlik_hata_analizi.csv",
        "kantil_hata_analizi.csv",
        "feature_importance_consensus.csv",
        "importance_spearman_corr.csv",
    ]
    for fname in required_tables:
        assert (TABLES_DIR / fname).exists(), f"Eksik tablo: {fname}"
    assert (OUTPUT_DIR / "bulgular.json").exists()
    assert (OUTPUT_DIR / "run_log.txt").exists()
    assert len(list(PLOTS_DIR.glob("*.png"))) >= 16


def test_vif_feature_count_consistency() -> None:
    """Çıkarılan öznitelik sayısı + kalan sayısı = toplam öznitelik sayısı."""
    bulgular = json.loads((OUTPUT_DIR / "bulgular.json").read_text(encoding="utf-8"))
    oi = bulgular["on_isleme"]
    assert oi["vif_dropped_count"] + oi["vif_remaining_count"] == oi["vif_total_features"]

    vif_before = pd.read_csv(TABLES_DIR / "vif_before.csv")
    vif_after = pd.read_csv(TABLES_DIR / "vif_after.csv")
    assert len(vif_before) == oi["vif_total_features"]
    assert len(vif_after) == oi["vif_remaining_count"]


def test_metrics_csv_matches_bulgular_json() -> None:
    """model_comparison_metrics.csv ile bulgular.json test metriklerinin birebir eşleşmesini doğrular."""
    bulgular = json.loads((OUTPUT_DIR / "bulgular.json").read_text(encoding="utf-8"))
    csv_df = pd.read_csv(TABLES_DIR / "model_comparison_metrics.csv")
    csv_test = csv_df[csv_df["Split"] == "Test"].set_index("Model")

    for row in bulgular["modeller"]["test_metrics"]:
        mname = row["Model"]
        assert mname in csv_test.index
        for col in ["RMSE", "MAE", "MAPE_pct", "R2", "Adjusted_R2", "Train_Test_R2_Farki", "Val_Test_RMSE_Farki"]:
            assert abs(float(row[col]) - float(csv_test.loc[mname, col])) < 1e-6


def test_ann_5seed_and_bootstrap_consistency() -> None:
    """PyTorch_ANN_Opt_seed42 ve PyTorch_ANN_Opt_5seed_Ort satırlarının ann_final_5seed.csv (ddof=1) ile uyumu."""
    bulgular = json.loads((OUTPUT_DIR / "bulgular.json").read_text(encoding="utf-8"))
    ann_5 = pd.read_csv(TABLES_DIR / "ann_final_5seed.csv")
    assert len(ann_5) == 5

    comp_df = pd.read_csv(TABLES_DIR / "model_comparison_metrics.csv")
    for split_name, prefix in [("Train", "Train_"), ("Validation", "Val_"), ("Test", "")]:
        sub = comp_df[comp_df["Split"] == split_name].set_index("Model")
        row42 = ann_5[ann_5["Seed"] == 42].iloc[0]
        assert abs(float(sub.loc["PyTorch_ANN_Opt_seed42", "RMSE"]) - float(row42[f"{prefix}RMSE"])) < 1e-4
        assert abs(float(sub.loc["PyTorch_ANN_Opt_5seed_Ort", "RMSE"]) - round(float(ann_5[f"{prefix}RMSE"].mean()), 4)) < 1e-4
        assert abs(float(sub.loc["PyTorch_ANN_Opt_5seed_Ort", "RMSE_Std"]) - round(float(ann_5[f"{prefix}RMSE"].std(ddof=1)), 4)) < 1e-4

    boot_df = pd.read_csv(TABLES_DIR / "bootstrap_test_ci.csv")
    assert "PyTorch_ANN_Opt_seed42" in set(boot_df["Model"])
    assert "PyTorch_ANN_Opt_5seed_Ort" in set(boot_df["Model"])
    assert len(boot_df) == len(bulgular["modeller"]["bootstrap_test_ci"])


def test_error_analysis_consistency() -> None:
    """Hata analizi tablolarının satır sayıları ve matematiksel tutarlılığını doğrular."""
    preds_df = pd.read_csv(TABLES_DIR / "test_tahminleri.csv")
    assert len(preds_df) == 1198

    hourly_df = pd.read_csv(TABLES_DIR / "saatlik_hata_analizi.csv")
    weighted_mae = float(np.sum(hourly_df["N"] * hourly_df["MAE"]) / np.sum(hourly_df["N"]))
    comp_df = pd.read_csv(TABLES_DIR / "model_comparison_metrics.csv")
    xgb_mae = float(comp_df[(comp_df["Model"] == "XGBoost_Opt") & (comp_df["Split"] == "Test")]["MAE"].iloc[0])
    assert abs(weighted_mae - xgb_mae) < 1e-4

    quant_df = pd.read_csv(TABLES_DIR / "kantil_hata_analizi.csv")
    assert int(quant_df["N"].sum()) == 1198

    worst_df = pd.read_csv(TABLES_DIR / "en_kotu_tahminler.csv")
    assert len(worst_df) == 10
    assert worst_df["Mutlak_Hata"].is_monotonic_decreasing

    recomputed = (preds_df["Gercek_CO_GT"] - preds_df["XGBoost_Opt"]).abs().sort_values(ascending=False).head(10).to_numpy()
    assert np.allclose(worst_df["Mutlak_Hata"].to_numpy(), recomputed, atol=1e-3)
