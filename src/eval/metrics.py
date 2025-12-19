# src/eval/metrics.py
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class BinaryMetrics:
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float
    f1: float
    prevalence: float       # Gerçek pozitif oranı
    predicted_rate: float   # Modelin pozitif dediği oran


def compute_binary_metrics(y_true, y_pred) -> BinaryMetrics:
    """
    y_true: 0/1 veya bool array (gerçek event var mı?)
    y_pred: 0/1 veya bool array (model event dedi mi?)
    """
    yt = np.asarray(y_true).astype(int)
    yp = np.asarray(y_pred).astype(int)

    tp = int(((yt == 1) & (yp == 1)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    prevalence = (tp + fn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) > 0 else 0.0
    predicted_rate = (tp + fp) / (tp + fp + fn + tn) if (tp + fp + fn + tn) > 0 else 0.0

    return BinaryMetrics(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=precision,
        recall=recall,
        f1=f1,
        prevalence=prevalence,
        predicted_rate=predicted_rate,
    )
