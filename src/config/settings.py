# veri yolları, kolon adları, pencere boyları, sabit ayarlar
# src/config/settings.py

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

OUTPUTS_DIR = DATA_DIR / "outputs"
MODELS_DIR = PROJECT_ROOT / "models" / "farm_models"


DEFAULT_TZ = "Europe/Istanbul"

# Merge anahtarları (tüm dosyalarda olması beklenenler)
KEY_COLS = ["region", "farm_id", "cage_id"]


@dataclass(frozen=True)
class RawFiles:
    clean_csv: Path
    truth_csv: Path
    sensor_fault_csv: Path


def _pick_first(patterns: list[str]) -> Path:
    """data/raw içinde patternlerden ilk eşleşeni döndürür."""
    candidates: list[Path] = []
    for pat in patterns:
        candidates.extend(sorted(RAW_DIR.glob(pat)))
    if not candidates:
        raise FileNotFoundError(
            f"data/raw altında beklenen dosyalar bulunamadı. "
            f"Aranan patternler: {patterns}. Mevcut dosyalar: {[p.name for p in RAW_DIR.glob('*.csv')]}"
        )
    return candidates[0]


def resolve_raw_files() -> RawFiles:
    """
    Dosya adlarını sormadan otomatik bulur.
    İstersen environment ile override edebilirsin:
      AQ_CLEAN, AQ_TRUTH, AQ_SENSOR_FAULT
    """
    env_clean = os.getenv("AQ_CLEAN")
    env_truth = os.getenv("AQ_TRUTH")
    env_fault = os.getenv("AQ_SENSOR_FAULT")

    if env_clean and env_truth and env_fault:
        return RawFiles(
            clean_csv=Path(env_clean),
            truth_csv=Path(env_truth),
            sensor_fault_csv=Path(env_fault),
        )

    clean = _pick_first(["*anomaly_clean*.csv", "*clean*.csv"])
    truth = _pick_first(["*base_truth*.csv", "*truth*.csv"])
    fault = _pick_first(["*sensor_faulty*.csv", "*fault*.csv"])

    return RawFiles(clean_csv=clean, truth_csv=truth, sensor_fault_csv=fault)

