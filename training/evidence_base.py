#!/usr/bin/env python3
"""
Отбор признаков для обоих таргетов (Cash-Out и Cash-In).

"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SPLIT = ROOT / "training" / "splits" / "train.csv"
OUT = ROOT / "training"
SEED = 42
N_PERM = 100

TARGETS = {"out": "requested_cash_out", "in": "requested_cash_in"}

CATS = ["day_of_week", "month", "year", "is_holiday", "is_weekend", "week_of_month",
        "location_type_id", "has_recycling", "model_id", "center_id",
        "security_level", "operating_schedule", "inside_bank", "public_access"]
CONTS = ["requested_cash_out_lag_1", "requested_cash_out_lag_7", "requested_cash_out_lag_14",
         "requested_cash_out_lag_28", "requested_cash_out_rolling_mean_7",
         "requested_cash_out_rolling_mean_14", "requested_cash_out_rolling_mean_28",
         "requested_cash_in_lag_1", "requested_cash_in_lag_7", "requested_cash_in_lag_14",
         "requested_cash_in_lag_28", "requested_cash_in_rolling_mean_7",
         "requested_cash_in_rolling_mean_14", "requested_cash_in_rolling_mean_28",
         "balance_lag_1", "history_days",
         "key_rate", "inflation", "non_cash_volume"]
DOMAIN_KEEP = {"is_holiday", "year", "day_of_week", "month", "is_weekend"}


def corr_ratio(x, y):
    x = pd.Series(x).reset_index(drop=True)
    y = pd.Series(y).reset_index(drop=True)
    m = x.notna()  # NaN-защита: если признак имеет пропуски, считаем по полным парам
    x, y = x[m], y[m]
    if len(x) < 2 or x.nunique() < 2:
        return 0.0
    ymean = y.mean()
    ss_b = ((y.groupby(x).transform("mean") - ymean) ** 2).sum()
    ss_t = ((y - ymean) ** 2).sum()
    return float(ss_b / ss_t) if ss_t > 0 else 0.0


def spearman_abs(x, y):
    x = pd.Series(x).reset_index(drop=True)
    y = pd.Series(y).reset_index(drop=True)
    return float(abs(x.corr(y, method="spearman")))


def build_for_target(train, target):
    y = train[target].astype(float)
    rng = np.random.default_rng(SEED)
    null_cat, null_cont = [], []
    yarr = y.to_numpy()
    for _ in range(N_PERM):
        ysh = rng.permutation(yarr)
        null_cat.append(max(corr_ratio(train[c], ysh) for c in CATS))
        null_cont.append(max(spearman_abs(train[c], ysh) for c in CONTS))
    null_cat = np.asarray(null_cat); null_cont = np.asarray(null_cont)
    thr_cat = float(null_cat.mean() + 3 * null_cat.std())
    thr_cont = float(null_cont.mean() + 3 * null_cont.std())

    rows = [(c, "category", corr_ratio(train[c], y)) for c in CATS]
    rows += [(c, "continuous", spearman_abs(train[c], y)) for c in CONTS]
    ev = pd.DataFrame(rows, columns=["feature", "type", "evidence"])
    ev["threshold"] = np.where(ev["type"] == "category", thr_cat, thr_cont)
    ev["above_noise"] = ev["evidence"] > ev["threshold"]
    ev["domain_keep"] = ev["feature"].isin(DOMAIN_KEEP)
    def verdict(r):
        if r["above_noise"]:
            return "include"
        if r["domain_keep"]:
            return "include (domain rule)"
        return "не отличим от шума"
    ev["verdict"] = ev.apply(verdict, axis=1)
    ev = ev.sort_values("evidence", ascending=False).reset_index(drop=True)
    ev["evidence"] = ev["evidence"].round(5)
    ev["threshold"] = ev["threshold"].round(5)
    return ev, thr_cat, thr_cont, null_cat, null_cont


def main():
    df = pd.read_csv(SPLIT, parse_dates=["date"])
    train = df.sort_values(["atm_id", "date"]).reset_index(drop=True)
    print(f"Train: {len(train)} строк (splits/train.csv).")

    selected = {}
    for key, tgt in TARGETS.items():
        ev, thr_cat, thr_cont, null_cat, null_cont = build_for_target(train, tgt)
        print(f"\n===== ТАРГЕТ: {tgt} ({key}) =====")
        print(f"Порог η² mean+3σ = {thr_cat:.5f} (p99={np.percentile(null_cat,99):.5f}); "
              f"|Спирмен| mean+3σ = {thr_cont:.5f} (p99={np.percentile(null_cont,99):.5f})")
        print(ev[["feature", "type", "evidence", "threshold", "above_noise", "verdict"]]
              .to_string(index=False))
        excluded = ev.loc[ev["verdict"] == "не отличим от шума", "feature"].tolist()
        selected[key] = {"target": tgt, "excluded": excluded}
        print(f"Исключены: {excluded}")
        top3 = ev.head(3)["feature"].tolist()
        kept_near_floor = ev.loc[(ev["verdict"].str.startswith("include")) &
                                 (ev["evidence"] > ev["threshold"]) &
                                 (ev["evidence"] - ev["threshold"] < ev["threshold"] * 0.05),
                                 "feature"].tolist()
        print(f"  Примечание: топ-признаки — автокорреляции таргета ({top3}). "
              f"Порог шума мал, отсеивается мало признаков; у шумового порога (в пределах 5% от порога) "
              f"остаются: {kept_near_floor or 'нет'}. «Отбор» почти не сужает набор — сигнал о слабой "
              f"дискриминативности, а не строгом селекторе.")

    all_excluded = sorted(set(selected["out"]["excluded"]) | set(selected["in"]["excluded"]))
    selected["_shared_excluded_for_training"] = all_excluded
    (OUT / "selected_features.json").write_text(
        json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nСохранено: selected_features.json")
    print(f"Единый набор исключений для обучения: {all_excluded}")


if __name__ == "__main__":
    main()