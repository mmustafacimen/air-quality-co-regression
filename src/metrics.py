"""Regresyon değerlendirme metrikleri, MAPE uyarısı, val-test dağılım analizi ve bootstrap CI."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import RANDOM_STATE, TABLES_DIR


def adjusted_r2_score(y_true: np.ndarray, y_pred: np.ndarray, n_features: int) -> float:
    """Düzeltilmiş R² (Adjusted R²) hesaplar: 1 - (1 - R²) * (n - 1) / (n - p - 1)."""
    n = len(y_true)
    r2 = r2_score(y_true, y_pred)
    if n <= n_features + 1:
        return float("nan")
    return float(1.0 - (1.0 - r2) * (n - 1) / (n - n_features - 1))


def mape_score(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    """Ortalama Mutlak Yüzde Hata (MAPE %) hesaplar."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    denom = np.maximum(np.abs(y_true_arr), eps)
    return float(np.mean(np.abs((y_true_arr - y_pred_arr) / denom)) * 100.0)


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    n_features: int,
) -> dict[str, float]:
    """Zorunlu regresyon metriklerini (RMSE, MAE, MAPE, R2, Adjusted R2) döndürür."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    return {
        "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
        "MAE": float(mean_absolute_error(yt, yp)),
        "MAPE_pct": mape_score(yt, yp),
        "R2": float(r2_score(yt, yp)),
        "Adjusted_R2": adjusted_r2_score(yt, yp, n_features),
    }


def save_mape_warning_note(y_test: np.ndarray, test_preds: dict[str, np.ndarray]) -> dict:
    """Hedefin sıfıra yakın değerlerinde MAPE şişme riskini nicel olarak raporlar."""
    yt = np.asarray(y_test, dtype=float)
    n_lt_05 = int(np.sum(yt < 0.5))
    n_lt_10 = int(np.sum(yt < 1.0))
    rows = []
    for mname, yp in test_preds.items():
        ape = np.abs((yt - yp) / np.maximum(np.abs(yt), 1e-8)) * 100.0
        share_lt_05 = float(np.sum(ape[yt < 0.5]) / np.sum(ape) * 100.0) if n_lt_05 > 0 else 0.0
        rows.append({
            "Model": mname,
            "Hedef_Min": round(float(yt.min()), 4),
            "Gozlem_lt_0.5_Sayisi": n_lt_05,
            "Gozlem_lt_1.0_Sayisi": n_lt_10,
            "MAPE_Genel_Pct": round(float(np.mean(ape)), 4),
            "lt_0.5_MAPE_Payi_Pct": round(share_lt_05, 2),
            "Not": "CO(GT) < 0.5 mg/m3 degerlerinde kucuk mutlak hatalar yuzde hatayi orantisiz sisirir.",
        })
    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "mape_uyari_notu.csv", index=False)
    return {
        "target_min_test": round(float(yt.min()), 4),
        "count_lt_0_5": n_lt_05,
        "count_lt_1_0": n_lt_10,
    }


def save_val_test_distribution_table(
    y_val: np.ndarray,
    dt_val: pd.Series,
    y_test: np.ndarray,
    dt_test: pd.Series,
) -> pd.DataFrame:
    """Validation ve Test hedef dağılımını (genel + aylık) kaydeder."""
    rows = []
    for split_name, y_arr, dt_s in [("Validation", y_val, dt_val), ("Test", y_test, dt_test)]:
        s = pd.Series(y_arr)
        rows.append({
            "Split": split_name,
            "Ay": "TUMU",
            "N": len(s),
            "Mean": round(float(s.mean()), 4),
            "Std": round(float(s.std()), 4),
            "Min": round(float(s.min()), 4),
            "Max": round(float(s.max()), 4),
        })
        tmp = pd.DataFrame({"y": y_arr, "month": pd.to_datetime(dt_s).dt.to_period("M").astype(str)})
        for m, grp in tmp.groupby("month"):
            rows.append({
                "Split": split_name,
                "Ay": m,
                "N": len(grp),
                "Mean": round(float(grp["y"].mean()), 4),
                "Std": round(float(grp["y"].std()), 4),
                "Min": round(float(grp["y"].min()), 4),
                "Max": round(float(grp["y"].max()), 4),
            })
    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "val_test_dagilim_karsilastirmasi.csv", index=False)
    return df


def compute_bootstrap_test_ci(
    y_test: np.ndarray,
    test_preds: dict[str, np.ndarray],
    n_bootstrap: int = 1000,
) -> tuple[pd.DataFrame, dict]:
    """Test RMSE için 1000 tekrarlı %95 bootstrap güven aralıkları ve en iyi 2 model farkını hesaplar."""
    rng = np.random.RandomState(RANDOM_STATE)
    yt = np.asarray(y_test, dtype=float)
    n = len(yt)
    indices = rng.randint(0, n, size=(n_bootstrap, n))

    boot_rmses: dict[str, np.ndarray] = {}
    rows = []
    for mname, yp in test_preds.items():
        yp_arr = np.asarray(yp, dtype=float)
        sq_err = (yt - yp_arr) ** 2
        rmses = np.sqrt(np.mean(sq_err[indices], axis=1))
        boot_rmses[mname] = rmses
        point = float(np.sqrt(np.mean(sq_err)))
        ci_lo, ci_hi = np.percentile(rmses, [2.5, 97.5])
        note = (
            "5 tohumun ortalama tahmini (ensemble) uzerinden hesaplanan RMSE; "
            "model_comparison_metrics.csv'deki 5 ayri tohum RMSE ortalamasindan matematiksel olarak farklidir."
            if mname == "PyTorch_ANN_Opt_5seed_Ort"
            else "Tek model tahmini uzerinden bootstrap."
        )
        rows.append({
            "Model": mname,
            "Test_RMSE": round(point, 4),
            "CI_95_Alt": round(float(ci_lo), 4),
            "CI_95_Ust": round(float(ci_hi), 4),
            "Boot_Std": round(float(np.std(rmses)), 4),
            "Not": note,
        })

    ci_df = pd.DataFrame(rows).sort_values("Test_RMSE").reset_index(drop=True)
    ci_df.to_csv(TABLES_DIR / "bootstrap_test_ci.csv", index=False)

    best1 = str(ci_df.iloc[0]["Model"])
    best2 = str(ci_df.iloc[1]["Model"])
    diff_samples = boot_rmses[best1] - boot_rmses[best2]
    diff_ci = {
        "model_1": best1,
        "model_2": best2,
        "mean_diff_rmse": round(float(np.mean(diff_samples)), 4),
        "ci_95_lower": round(float(np.percentile(diff_samples, 2.5)), 4),
        "ci_95_upper": round(float(np.percentile(diff_samples, 97.5)), 4),
    }
    return ci_df, diff_ci
