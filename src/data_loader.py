"""Veri yükleme, temizleme, döngüsel zaman özniteliği mühendisliği ve bölme stratejileri."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.config import (
    CYCLICAL_FEATURES,
    DATA_PATH,
    DROP_HIGH_MISSING_COLS,
    PHYSICAL_FEATURES,
    RANDOM_STATE,
    TABLES_DIR,
    TARGET_COL,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)


@dataclass
class DatasetSplit:
    """Gün bazlı gruplanmış Train / Validation / Test veri setleri."""

    X_train: pd.DataFrame
    y_train: pd.Series
    dt_train: pd.Series
    groups_train: np.ndarray
    X_val: pd.DataFrame
    y_val: pd.Series
    dt_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    dt_test: pd.Series
    raw_summary: dict


@dataclass
class ChronologicalSplit:
    """Kronolojik ilk %80 Eğitim / son %20 Test veri seti."""

    X_train: pd.DataFrame
    y_train: pd.Series
    dt_train: pd.Series
    groups_train: np.ndarray
    X_test: pd.DataFrame
    y_test: pd.Series
    dt_test: pd.Series
    summary: dict


def load_and_clean_raw(csv_path: Path = DATA_PATH) -> tuple[pd.DataFrame, dict]:
    """Ham CSV dosyasını okur, -200 kodlu eksikleri NaN yapar, döngüsel zaman öznitelikleri ekler."""
    df = pd.read_csv(csv_path)
    df = df.dropna(how="all", axis=1).dropna(how="all", axis=0).copy()
    raw_rows = len(df)
    raw_cols = len(df.columns)

    df["DateTime"] = pd.to_datetime(df["Date"].str.strip() + " " + df["Time"].str.strip())
    df = df.sort_values("DateTime").reset_index(drop=True)

    numeric_cols = [c for c in df.columns if c not in ("Date", "Time", "DateTime")]
    df[numeric_cols] = df[numeric_cols].replace(-200, np.nan)
    missing_rates_raw = (df[numeric_cols].isna().mean() * 100.0).round(4).to_dict()

    cols_to_drop = [c for c in DROP_HIGH_MISSING_COLS if c in df.columns]
    df = df.drop(columns=cols_to_drop)

    before_target_drop = len(df)
    df = df.dropna(subset=[TARGET_COL]).reset_index(drop=True)
    after_target_drop = len(df)

    hour = df["DateTime"].dt.hour.astype(float)
    dow = df["DateTime"].dt.dayofweek.astype(float)
    month = (df["DateTime"].dt.month - 1).astype(float)

    df["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    df["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    df["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    df["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)

    target_stats = {
        "mean": round(float(df[TARGET_COL].mean()), 4),
        "std": round(float(df[TARGET_COL].std()), 4),
        "min": round(float(df[TARGET_COL].min()), 4),
        "q25": round(float(df[TARGET_COL].quantile(0.25)), 4),
        "median": round(float(df[TARGET_COL].median()), 4),
        "q75": round(float(df[TARGET_COL].quantile(0.75)), 4),
        "max": round(float(df[TARGET_COL].max()), 4),
    }

    summary = {
        "raw_rows": raw_rows,
        "raw_cols": raw_cols,
        "dropped_high_missing_cols": cols_to_drop,
        "missing_rates_raw_pct": missing_rates_raw,
        "rows_with_valid_target": after_target_drop,
        "rows_dropped_missing_target": before_target_drop - after_target_drop,
        "date_start": str(df["DateTime"].iloc[0]),
        "date_end": str(df["DateTime"].iloc[-1]),
        "target_stats": target_stats,
    }
    return df, summary


def split_day_grouped(csv_path: Path = DATA_PATH) -> DatasetSplit:
    """Gün bazlı GroupShuffleSplit ile Train (%70) / Validation (%15) / Test (%15) ayırır."""
    df, summary = load_and_clean_raw(csv_path)
    feature_cols = PHYSICAL_FEATURES + CYCLICAL_FEATURES
    assert abs((TRAIN_RATIO + VAL_RATIO + TEST_RATIO) - 1.0) < 1e-9

    day_groups = df["DateTime"].dt.date.astype(str).to_numpy()
    gss1 = GroupShuffleSplit(n_splits=1, test_size=(VAL_RATIO + TEST_RATIO), random_state=RANDOM_STATE)
    train_idx, temp_idx = next(gss1.split(df, df[TARGET_COL], groups=day_groups))

    temp_df = df.iloc[temp_idx].reset_index(drop=True)
    temp_groups = day_groups[temp_idx]
    val_frac_in_temp = VAL_RATIO / (VAL_RATIO + TEST_RATIO)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=(1.0 - val_frac_in_temp), random_state=RANDOM_STATE)
    val_rel_idx, test_rel_idx = next(gss2.split(temp_df, temp_df[TARGET_COL], groups=temp_groups))

    train_df = df.iloc[train_idx].sort_values("DateTime").reset_index(drop=True)
    val_df = temp_df.iloc[val_rel_idx].sort_values("DateTime").reset_index(drop=True)
    test_df = temp_df.iloc[test_rel_idx].sort_values("DateTime").reset_index(drop=True)

    train_day_ids = pd.factorize(train_df["DateTime"].dt.date)[0]

    summary["split_strategy"] = "Gun_Bazli_GroupShuffleSplit"
    summary["split_sizes"] = {"train": len(train_df), "val": len(val_df), "test": len(test_df)}
    summary["unique_days"] = {
        "train": int(train_df["DateTime"].dt.date.nunique()),
        "val": int(val_df["DateTime"].dt.date.nunique()),
        "test": int(test_df["DateTime"].dt.date.nunique()),
    }
    summary["split_ranges"] = {
        "train": f"{train_df['DateTime'].iloc[0]} -> {train_df['DateTime'].iloc[-1]}",
        "val": f"{val_df['DateTime'].iloc[0]} -> {val_df['DateTime'].iloc[-1]}",
        "test": f"{test_df['DateTime'].iloc[0]} -> {test_df['DateTime'].iloc[-1]}",
    }

    _save_veri_ozeti_csv(summary)

    return DatasetSplit(
        X_train=train_df[feature_cols].copy(),
        y_train=train_df[TARGET_COL].copy(),
        dt_train=train_df["DateTime"].copy(),
        groups_train=train_day_ids,
        X_val=val_df[feature_cols].copy(),
        y_val=val_df[TARGET_COL].copy(),
        dt_val=val_df["DateTime"].copy(),
        X_test=test_df[feature_cols].copy(),
        y_test=test_df[TARGET_COL].copy(),
        dt_test=test_df["DateTime"].copy(),
        raw_summary=summary,
    )


def split_chronological_80_20(csv_path: Path = DATA_PATH) -> ChronologicalSplit:
    """Kronolojik olarak ilk %80 Eğitim, son %20 Test şeklinde böler."""
    df, summary = load_and_clean_raw(csv_path)
    feature_cols = PHYSICAL_FEATURES + CYCLICAL_FEATURES
    split_idx = int(len(df) * 0.80)

    train_df = df.iloc[:split_idx].reset_index(drop=True)
    test_df = df.iloc[split_idx:].reset_index(drop=True)
    train_day_ids = pd.factorize(train_df["DateTime"].dt.date)[0]

    chrono_summary = {
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "train_range": f"{train_df['DateTime'].iloc[0]} -> {train_df['DateTime'].iloc[-1]}",
        "test_range": f"{test_df['DateTime'].iloc[0]} -> {test_df['DateTime'].iloc[-1]}",
    }
    return ChronologicalSplit(
        X_train=train_df[feature_cols].copy(),
        y_train=train_df[TARGET_COL].copy(),
        dt_train=train_df["DateTime"].copy(),
        groups_train=train_day_ids,
        X_test=test_df[feature_cols].copy(),
        y_test=test_df[TARGET_COL].copy(),
        dt_test=test_df["DateTime"].copy(),
        summary=chrono_summary,
    )


def _save_veri_ozeti_csv(summary: dict) -> None:
    """outputs/tables/veri_ozeti.csv dosyasını oluşturur."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    rows = [
        {"Kategori": "Genel", "Kalem": "Ham_Satir_Sayisi", "Deger": summary["raw_rows"]},
        {"Kategori": "Genel", "Kalem": "Ham_Sutun_Sayisi", "Deger": summary["raw_cols"]},
        {"Kategori": "Genel", "Kalem": "Tarih_Baslangic", "Deger": summary["date_start"]},
        {"Kategori": "Genel", "Kalem": "Tarih_Bitis", "Deger": summary["date_end"]},
        {"Kategori": "Temizlik", "Kalem": "Atilan_Yuksek_Eksik_Sutunlar", "Deger": ",".join(summary["dropped_high_missing_cols"])},
        {"Kategori": "Temizlik", "Kalem": "Hedef_Eksik_Atilan_Satir", "Deger": summary["rows_dropped_missing_target"]},
        {"Kategori": "Temizlik", "Kalem": "Gecerli_Hedef_Satir_Sayisi", "Deger": summary["rows_with_valid_target"]},
    ]
    for col, rate in summary["missing_rates_raw_pct"].items():
        rows.append({"Kategori": "Eksik_Orani_Pct", "Kalem": col, "Deger": rate})
    for k, v in summary["target_stats"].items():
        rows.append({"Kategori": "Hedef_CO_GT_Istatistik", "Kalem": k, "Deger": v})
    for k, v in summary["split_sizes"].items():
        rows.append({"Kategori": "Bolme_Boyutu", "Kalem": k, "Deger": v})
    for k, v in summary["split_ranges"].items():
        rows.append({"Kategori": "Bolme_Tarih_Araligi", "Kalem": k, "Deger": v})

    pd.DataFrame(rows).to_csv(TABLES_DIR / "veri_ozeti.csv", index=False)
