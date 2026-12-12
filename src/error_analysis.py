"""Test seti hata analizi, artık dağılımları, en kötü tahminler, saatlik ve kantil MAE analizi."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import PLOTS_DIR, TABLES_DIR
from src.data_loader import DatasetSplit

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

INSPECT_RAW_SENSORS: list[str] = [
    "PT08.S2(NMHC)",
    "C6H6(GT)",
    "NOx(GT)",
    "PT08.S4(NO2)",
    "PT08.S1(CO)",
    "T",
    "RH",
]


def run_error_analysis(
    split: DatasetSplit,
    test_preds: dict[str, np.ndarray],
    primary_model: str = "XGBoost_Opt",
) -> dict:
    """Tüm modeller için test hata analizini üretir ve özet bulguları döndürür."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    y_true = split.y_test.to_numpy(dtype=float)
    dt_test = pd.to_datetime(split.dt_test)
    assert len(y_true) == 1198, f"Test seti 1198 satır olmalı, gelen: {len(y_true)}"

    # (a) Tüm modellerin test tahminlerini hizala ve kaydet
    pred_df = pd.DataFrame({
        "Tarih": dt_test.dt.strftime("%Y-%m-%d"),
        "Saat": dt_test.dt.hour,
        "Gercek_CO_GT": np.round(y_true, 4),
    })
    for mname, yp in test_preds.items():
        pred_df[mname] = np.round(np.asarray(yp, dtype=float), 6)
    assert len(pred_df) == 1198
    pred_df.to_csv(TABLES_DIR / "test_tahminleri.csv", index=False)

    # (b) 2xN artık (residual) analizi grafiği
    _plot_residuals_grid(y_true, test_preds)

    # (c) En iyi modelin (XGBoost_Opt) en kötü 10 tahmini + ham sensör değerleri
    yp_best = np.asarray(test_preds[primary_model], dtype=float)
    err = y_true - yp_best
    abs_err = np.abs(err)

    worst_df = pd.DataFrame({
        "Tarih": dt_test.dt.strftime("%Y-%m-%d"),
        "Saat": dt_test.dt.hour,
        "Gercek_CO_GT": y_true,
        "Tahmin_CO_GT": yp_best,
        "Hata": err,
        "Mutlak_Hata": abs_err,
    })
    raw_test = split.X_test[INSPECT_RAW_SENSORS].reset_index(drop=True)
    for col in INSPECT_RAW_SENSORS:
        worst_df[col] = raw_test[col]
    worst_df["Imputed_Mi"] = raw_test.isna().any(axis=1)

    top10_worst = worst_df.sort_values("Mutlak_Hata", ascending=False).head(10).reset_index(drop=True)
    top10_worst.to_csv(TABLES_DIR / "en_kotu_tahminler.csv", index=False)

    # (d) Saatlik MAE ve hedef kantil MAE tabloları + 2 panelli grafik
    hourly_df = (
        pd.DataFrame({"Saat": dt_test.dt.hour, "Abs_Err": abs_err})
        .groupby("Saat", as_index=False)
        .agg(N=("Abs_Err", "count"), MAE=("Abs_Err", "mean"))
        .sort_values("Saat")
        .reset_index(drop=True)
    )
    hourly_df.to_csv(TABLES_DIR / "saatlik_hata_analizi.csv", index=False)

    q_labels = ["Dusuk_Kantil (Q1)", "Orta_Kantil (Q2)", "Yuksek_Kantil (Q3)"]
    quant_bins = pd.qcut(y_true, q=3, labels=q_labels)
    quantile_df = (
        pd.DataFrame({"Kantil": quant_bins, "Gercek": y_true, "Abs_Err": abs_err})
        .groupby("Kantil", observed=False, as_index=False)
        .agg(
            N=("Abs_Err", "count"),
            CO_Min=("Gercek", "min"),
            CO_Max=("Gercek", "max"),
            MAE=("Abs_Err", "mean"),
        )
    )
    quantile_df.to_csv(TABLES_DIR / "kantil_hata_analizi.csv", index=False)

    _plot_hourly_and_quantile_mae(hourly_df, quantile_df, primary_model)

    worst_hour_row = hourly_df.loc[hourly_df["MAE"].idxmax()]
    best_hour_row = hourly_df.loc[hourly_df["MAE"].idxmin()]
    return {
        "primary_model": primary_model,
        "test_row_count": len(pred_df),
        "worst_10_max_abs_error": round(float(top10_worst["Mutlak_Hata"].max()), 4),
        "worst_10_imputed_count": int(top10_worst["Imputed_Mi"].sum()),
        "worst_hour": int(worst_hour_row["Saat"]),
        "worst_hour_mae": round(float(worst_hour_row["MAE"]), 4),
        "best_hour": int(best_hour_row["Saat"]),
        "best_hour_mae": round(float(best_hour_row["MAE"]), 4),
        "quantile_mae": {
            str(r["Kantil"]): round(float(r["MAE"]), 4) for _, r in quantile_df.iterrows()
        },
    }


def _plot_residuals_grid(y_true: np.ndarray, test_preds: dict[str, np.ndarray]) -> None:
    """Tüm modeller için 2xN artık vs tahmin ve artık dağılımı grafiğini üretir."""
    names = list(test_preds.keys())
    n_models = len(names)
    fig, axes = plt.subplots(2, n_models, figsize=(3.6 * n_models, 7.5))

    for col_idx, mname in enumerate(names):
        yp = np.asarray(test_preds[mname], dtype=float)
        res = y_true - yp

        ax_top = axes[0, col_idx]
        ax_top.scatter(yp, res, alpha=0.35, s=10, color="#1f77b4")
        ax_top.axhline(0.0, color="red", linestyle="--", linewidth=1)
        ax_top.set_title(mname, fontsize=9, fontweight="bold")
        ax_top.set_xlabel("Tahmin", fontsize=8)
        if col_idx == 0:
            ax_top.set_ylabel("Artık (Gerçek - Tahmin)", fontsize=8)

        ax_bot = axes[1, col_idx]
        sns.histplot(res, kde=True, bins=25, ax=ax_bot, color="#2ca02c")
        ax_bot.axvline(0.0, color="red", linestyle="--", linewidth=1)
        ax_bot.set_xlabel("Artık Hata", fontsize=8)
        if col_idx == 0:
            ax_bot.set_ylabel("Frekans", fontsize=8)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "12_residual_analysis.png", dpi=180, bbox_inches="tight")
    plt.close()


def _plot_hourly_and_quantile_mae(
    hourly_df: pd.DataFrame,
    quantile_df: pd.DataFrame,
    primary_model: str,
) -> None:
    """Saatlik MAE ve hedef kantil MAE 2 panelli grafiğini üretir."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))

    axes[0].plot(hourly_df["Saat"], hourly_df["MAE"], marker="o", linewidth=2, color="#1f77b4")
    axes[0].set_xticks(range(0, 24, 2))
    axes[0].set_title(f"{primary_model}: Saat Bazında Test MAE", fontweight="bold")
    axes[0].set_xlabel("Günün Saati")
    axes[0].set_ylabel("MAE [mg/m³]")
    axes[0].grid(True, alpha=0.3)

    sns.barplot(data=quantile_df, x="Kantil", y="MAE", color="#ff7f0e", ax=axes[1])
    for idx, row in quantile_df.iterrows():
        axes[1].text(idx, row["MAE"] + 0.01, f"{row['MAE']:.3f} (N={int(row['N'])})", ha="center", fontsize=9)
    axes[1].set_title(f"{primary_model}: CO(GT) Kantillerine Göre Test MAE", fontweight="bold")
    axes[1].set_xlabel("Hedef Değişken Kantili")
    axes[1].set_ylabel("MAE [mg/m³]")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "13_hourly_and_quantile_mae.png", dpi=180, bbox_inches="tight")
    plt.close()
