#!/usr/bin/env python3
"""Общие функции обучения: загрузка витрины, единые хронологические сплиты,
метрики и реестр методов (что обучаемо в контуре, что нет).

Все методы работают ТОЛЬКО с единой витриной ml_train_daily и ЕДИНЫМ
хронологическим делением train/val/test (генерируется split_data.py).
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SPLITS = ROOT / "training" / "splits"
MODELS = ROOT / "training" / "models"

TARGET = "requested_cash_out"
TARGET_IN = "requested_cash_in"

# Единые хронологические границы
VAL_START = "2025-09-01"
TEST_START = "2026-01-01"

# Ключ и колонки-исключения (не признаки)
KEY_COLS = ["atm_id", "date", "currency_code"]
TARGET_COLS = [TARGET, TARGET_IN]
# Поля-утечки не входят в ml_train_daily вообще (исключены в eda_result)


def load_mart() -> pd.DataFrame:
    df = pd.read_csv(DATA / "ml_train_daily.csv", parse_dates=["date"])
    return df.sort_values(["atm_id", "date"]).reset_index(drop=True)


def make_splits(df: pd.DataFrame):
    """train: < VAL_START; val: [VAL_START, TEST_START); test: >= TEST_START."""
    v0, t0 = pd.Timestamp(VAL_START), pd.Timestamp(TEST_START)
    train = df[df["date"] < v0]
    val = df[(df["date"] >= v0) & (df["date"] < t0)]
    test = df[df["date"] >= t0]
    return train, val, test


def save_splits(df: pd.DataFrame):
    SPLITS.mkdir(parents=True, exist_ok=True)
    train, val, test = make_splits(df)
    train.to_csv(SPLITS / "train.csv", index=False)
    val.to_csv(SPLITS / "val.csv", index=False)
    test.to_csv(SPLITS / "test.csv", index=False)
    print(f"Сплиты сохранены в {SPLITS}: "
          f"train={len(train)}, val={len(val)}, test={len(test)}")
    return train, val, test


def load_split(name: str) -> pd.DataFrame:
    return pd.read_csv(SPLITS / f"{name}.csv", parse_dates=["date"])


def metrics(y_true, y_pred):
    """WAPE, MAE, RMSE, доля недооценки (under) и переоценки (over)."""
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    m = ~np.isnan(y_true) & ~np.isnan(y_pred)
    y_true, y_pred = y_true[m], y_pred[m]
    if len(y_true) == 0:
        return {"mae": None, "rmse": None, "wape": None,
                "under_pct": None, "over_pct": None, "n": 0}
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    den = float(np.sum(np.abs(y_true)))
    wape = float(np.sum(np.abs(y_true - y_pred)) / den * 100) if den > 0 else 0.0
    under = float(np.mean(y_pred < y_true)) * 100
    over = float(np.mean(y_pred > y_true)) * 100
    return {
        "mae": round(mae, 0), "rmse": round(rmse, 0),
        "wape": round(wape, 2), "under_pct": round(under, 2),
        "over_pct": round(over, 2), "n": int(len(y_true)),
    }



METHODS = {
    "naive_1": {"family": "baseline", "label": "Naive (вчера)"},
    "naive_7": {"family": "baseline", "label": "Naive сезонный (7 дн)"},
    "ets": {"family": "statistical", "label": "ETS (экспоненц. сглаживание)"},
    "sarima": {"family": "statistical", "label": "SARIMA"},
    "linear": {"family": "ml", "label": "Linear Ridge"},
    "random_forest": {"family": "ml", "label": "Random Forest"},
    "hist_gradient_boosting": {"family": "ml", "label": "HistGradientBoosting"},
    "mlp_torch": {"family": "nn", "label": "MLP (torch)"},
    "hybrid_arima_ml": {"family": "hybrid", "label": "Hybrid ARIMA + HGB (остатки)"},
    "lightgbm": {"family": "ml", "label": "LightGBM"},
    "catboost": {"family": "ml", "label": "CatBoost"},
    "prophet": {"family": "statistical", "label": "Prophet"},
}


FEATURES = [
    "day_of_week", "month", "year", "is_holiday", "is_weekend", "week_of_month",
    "location_type_id", "has_recycling", "model_id", "center_id",
    "security_level", "operating_schedule", "inside_bank", "public_access",
    "key_rate", "inflation", "non_cash_volume",
    "requested_cash_out_lag_1", "requested_cash_out_lag_7", "requested_cash_out_lag_14", "requested_cash_out_lag_28",
    "requested_cash_out_rolling_mean_7", "requested_cash_out_rolling_mean_14", "requested_cash_out_rolling_mean_28",
    "requested_cash_in_lag_1", "requested_cash_in_lag_7", "requested_cash_in_lag_14", "requested_cash_in_lag_28",
    "requested_cash_in_rolling_mean_7", "requested_cash_in_rolling_mean_14", "requested_cash_in_rolling_mean_28",
    "balance_lag_1", "history_days",
]

CATEGORICAL = [
    "day_of_week", "month", "year", "is_holiday", "is_weekend", "week_of_month",
    "location_type_id", "has_recycling", "model_id", "center_id",
    "security_level", "operating_schedule", "inside_bank", "public_access",
]

TARGETS = {"out": "requested_cash_out", "in": "requested_cash_in"}

# ЕДИНЫЙ источник истины — selected_features.json, который пишет evidence_base.py.
# Хардкод ниже — только фолбэк, если evidence_base не запускалась (чтобы не падать).
_DEFAULT_EXCLUDED = {"out": ["public_access"], "in": []}
try:
    _sel = json.loads((ROOT / "training" / "selected_features.json").read_text(encoding="utf-8"))
    EXCLUDED_BY_EVIDENCE = {k: v.get("excluded", []) for k, v in _sel.items()
                            if k in TARGETS and isinstance(v, dict)}
except (OSError, json.JSONDecodeError):
    import warnings as _w
    _w.warn("selected_features.json отсутствует/повреждён — используется ФОЛБЭК "
            f"EXCLUDED_BY_EVIDENCE={_DEFAULT_EXCLUDED}. Запустите training/evidence_base.py.",
            RuntimeWarning, stacklevel=2)
    EXCLUDED_BY_EVIDENCE = dict(_DEFAULT_EXCLUDED)
EXCLUDED_BY_EVIDENCE = {k: EXCLUDED_BY_EVIDENCE.get(k, _DEFAULT_EXCLUDED[k]) for k in TARGETS}

FEATURES_SELECTED = {}
CATEGORICAL_SELECTED = {}
LAG_COLS_SELECTED = {}
for _tk in TARGETS:
    FEATURES_SELECTED[_tk] = [c for c in FEATURES if c not in EXCLUDED_BY_EVIDENCE[_tk]]
    CATEGORICAL_SELECTED[_tk] = [c for c in CATEGORICAL if c not in EXCLUDED_BY_EVIDENCE[_tk]]
    LAG_COLS_SELECTED[_tk] = [c for c in FEATURES_SELECTED[_tk]
                              if c.endswith(("_lag_1", "_lag_7", "_lag_14", "_lag_28"))]

# Совместимость с прежним интерфейсом (Cash-Out — основной поток)
TARGET_KEY = "out"
TARGET = TARGETS[TARGET_KEY]
FEATURES_SELECTED_OUT = FEATURES_SELECTED["out"]
CATEGORICAL_SELECTED_OUT = CATEGORICAL_SELECTED["out"]
LAG_COLS_SELECTED_OUT = LAG_COLS_SELECTED["out"]


def model_dir(key: str, method: str) -> Path:
    """Директория результатов для (таргет, метод): training/models/<key>/<method>/."""
    d = MODELS / key / method
    d.mkdir(parents=True, exist_ok=True)
    return d