"""Proje sabitleri, yol tanımları ve deney konfigürasyonları."""

from pathlib import Path

RANDOM_STATE: int = 42

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_PATH: Path = PROJECT_ROOT / "data" / "AirQualityUCI.csv"
OUTPUT_DIR: Path = PROJECT_ROOT / "outputs"
PLOTS_DIR: Path = OUTPUT_DIR / "plots"
TABLES_DIR: Path = OUTPUT_DIR / "tables"

TARGET_COL: str = "CO(GT)"
DROP_HIGH_MISSING_COLS: tuple[str, ...] = ("NMHC(GT)",)

PHYSICAL_FEATURES: list[str] = [
    "PT08.S1(CO)",
    "C6H6(GT)",
    "PT08.S2(NMHC)",
    "NOx(GT)",
    "PT08.S3(NOx)",
    "NO2(GT)",
    "PT08.S4(NO2)",
    "PT08.S5(O3)",
    "T",
    "RH",
    "AH",
]

CYCLICAL_FEATURES: list[str] = [
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
]

TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15

SKEW_THRESHOLD: float = 0.75
WINSOR_LOWER_Q: float = 0.01
WINSOR_UPPER_Q: float = 0.99
ISOLATION_CONTAMINATION: float = 0.02
