#!/usr/bin/env python3
"""
Гибридная модель ARIMA + ML (HGB на остатках) для ДВУХ таргетов: Cash-Out (out) и Cash-In (in).
"""
from __future__ import annotations
import json, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from train_common import (load_split, metrics, METHODS, TARGETS,
                          FEATURES_SELECTED, CATEGORICAL_SELECTED, LAG_COLS_SELECTED,
                          model_dir)

METHOD = "hybrid_arima_ml"
RNG = 42

ARIMA_ORDER = (1, 1, 0)
ARIMA_SEASONAL = (1, 0, 0, 7)
VAL_START = pd.Timestamp("2025-09-01")


def save_results(key, **kw):
    d = model_dir(key, METHOD)
    base = dict(method=METHOD, target=key, target_col=TARGETS[key],
                family=METHODS[METHOD]["family"],
                label=METHODS[METHOD]["label"], metrics_1step=None,
                metrics_recursive7=None, features=None, runtime_sec=None, notes="")
    base.update({k: v for k, v in kw.items() if v is not None})
    (d / "results.json").write_text(json.dumps(base, ensure_ascii=False, indent=2),
                                    encoding="utf-8")


def save_preds(key, df, tag):
    if df is None or len(df) == 0:
        return
    df = df[["date", "atm_id", "y_true", "pred"]].rename(columns={"pred": "y_pred"})
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df.to_csv(model_dir(key, METHOD) / f"predictions_{tag}.csv", index=False)


def _fit_arima(y, order=None, seasonal=None):
    """SARIMA с недельной сезонностью на ряде ATM. Возвращает подогнанную модель."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    order = tuple(order) if order else ARIMA_ORDER
    seasonal = tuple(seasonal) if seasonal else ARIMA_SEASONAL
    return SARIMAX(y.astype(float), order=order, seasonal_order=seasonal).fit(disp=False)


def _one_step_arima(model, test_values):
    """one-step прогноз ARIMA на test (обновление состояния фактами). Возвращает ndarray."""
    app = model.apply(np.asarray(test_values, float), refit=False)
    fc = np.asarray(app.fittedvalues).ravel()
    n = len(test_values)
    return fc[-n:] if len(fc) >= n else fc


def _residuals_train(g, fitted):
    """Остатки (факт − in-sample 1-шаг ARIMA) по train-части ряда g."""
    # g отсортирован по date; fitted выровнен по всей истории (train+val).
    mask = g["date"] < VAL_START
    if mask.sum() == 0:
        return None
    # in-sample 1-шаг прогноз = fittedvalues (по позиции ряда g)
    return (g.loc[mask, "_target"].astype(float).values
            - np.asarray(fitted)[mask.values])


def recursive_predict_hybrid(key, fit_by_atm, model, enc, test, H=7):
    ctx_target = TARGETS[key]
    other = TARGETS["in"] if key == "out" else TARGETS["out"]
    features = FEATURES_SELECTED[key]
    test = test.dropna(subset=LAG_COLS_SELECTED[key]).copy()
    test = test.sort_values(["atm_id", "date"]).reset_index(drop=True)
    lag_cols = [f"{ctx_target}_lag_{k}" for k in (1, 7, 14, 28)]
    MIN_LAG = 28
    hold_cols = [c for c in features
                 if c.startswith(f"{other}_") or c == "balance_lag_1"
                 or c in ("key_rate", "inflation", "non_cash_volume")]
    records = []
    n_atms = len(test["atm_id"].unique())
    for ai, (aid, g) in enumerate(test.groupby("atm_id", sort=True)):
        if (ai + 1) % 25 == 0:
            print(f"  [rec7] ATM {ai + 1}/{n_atms}", flush=True)
        if aid not in fit_by_atm:
            continue
        m = fit_by_atm[aid]
        g = g.sort_values("date").reset_index(drop=True)
        dates = list(g["date"])
        actual = np.asarray(g[ctx_target].astype(float), dtype=float)
        n = len(dates)
        try:
            forecast = np.asarray(m.forecast(n)).ravel()   # многошаговый forecast на весь test
        except Exception:
            continue
        pred = [np.full(n, np.nan) for _ in range(H)]
        for s in range(1, H + 1):
            rows_idx = []
            row_list = []
            for i in range(MIN_LAG - 1, n - s):
                j = i + s
                row = g.iloc[j].copy()
                for lag in (1, 7, 14, 28):
                    kp = j - lag
                    if kp < 0:
                        row[f"{ctx_target}_lag_{lag}"] = np.nan
                    elif kp <= i:
                        row[f"{ctx_target}_lag_{lag}"] = actual[kp]
                    else:
                        row[f"{ctx_target}_lag_{lag}"] = pred[kp - i - 1][i]
                for win in (7, 14, 28):
                    vals = [actual[t] if t <= i else pred[t - i - 1][i]
                            for t in range(max(j - win, 0), j)]
                    row[f"{ctx_target}_rolling_mean_{win}"] = float(np.nanmean(vals)) if vals else np.nan
                for c in hold_cols:
                    row[c] = g.iloc[i][c]
                rows_idx.append(i)
                row_list.append(row)
            if not row_list:
                continue
            X = enc.transform(pd.DataFrame(row_list)[features])
            X = X.toarray() if hasattr(X, "toarray") else X
            P = model.predict(X)
            for ii, p in zip(rows_idx, P):
                final = max(float(forecast[ii + s]) + float(p), 0.0)
                pred[s - 1][ii] = final
                records.append((dates[ii + s], aid, float(actual[ii + s]), final, s))
    if not records:
        return None
    return pd.DataFrame(records, columns=["date", "atm_id", "y_true", "pred", "horizon"])


def fit_hybrid(hist, key, min_len=120, rng=RNG):
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.ensemble import HistGradientBoostingRegressor

    ctx_target = TARGETS[key]
    features = FEATURES_SELECTED[key]
    categorical = CATEGORICAL_SELECTED[key]
    lag_cols = LAG_COLS_SELECTED[key]

    fit_by_atm = {}
    resid_rows = []
    for aid, g in hist.groupby("atm_id", sort=True):
        g = g.sort_values("date")
        y = g[ctx_target].astype(float)
        if len(y) < min_len:
            continue
        try:
            m = _fit_arima(y)
        except Exception:
            continue
        fitted = np.asarray(m.fittedvalues).ravel()
        res = y.values[:len(fitted)] - fitted[:len(y)]
        fit_by_atm[aid] = m
        g = g.copy()
        for j in range(min(len(g), len(res))):
            r = g.iloc[j].copy()
            r["_resid"] = float(res[j])
            resid_rows.append(r)
    if not fit_by_atm or not resid_rows:
        return None

    resid_df = pd.DataFrame(resid_rows).dropna(subset=lag_cols)
    enc = ColumnTransformer([
        ("num", "passthrough", [c for c in features if c not in categorical]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    Xtr = enc.fit_transform(resid_df[features])
    Xtr = Xtr.toarray() if hasattr(Xtr, "toarray") else Xtr
    model = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.08, max_depth=7,
        l2_regularization=1.0, random_state=rng)
    model.fit(Xtr, resid_df["_resid"].values.astype(float))
    return fit_by_atm, model, enc


def build_arima_resid(key, hist, min_len=120):
    """ARIMA по ATM (один раз) + остатки по train-части + кодировщик.

    Дорогой шаг гибрида — делается один раз; дальше меняется только HGB на остатках.
    Возвращает (fit_by_atm, resid_df, enc) или None."""
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder
    ctx_target = TARGETS[key]
    features = FEATURES_SELECTED[key]
    categorical = CATEGORICAL_SELECTED[key]
    lag_cols = LAG_COLS_SELECTED[key]
    fit_by_atm = {}
    resid_rows = []
    for aid, g in hist.groupby("atm_id", sort=True):
        g = g.sort_values("date")
        y = g[ctx_target].astype(float)
        if len(y) < min_len:
            continue
        try:
            m = _fit_arima(y)
        except Exception:
            continue
        fit_by_atm[aid] = m
        g = g.copy(); g["_target"] = g[ctx_target]
        g["_fitted"] = np.asarray(m.fittedvalues).ravel()
        res = _residuals_train(g, g["_fitted"].values)
        if res is None:
            continue
        tr_g = g[g["date"] < VAL_START]
        for j, (_, r) in enumerate(tr_g.iterrows()):
            resid_rows.append({**r.drop(["_target", "_fitted"]).to_dict(), "_resid": float(res[j])})
    if not fit_by_atm or not resid_rows:
        return None
    resid_df = pd.DataFrame(resid_rows).dropna(subset=lag_cols)
    enc = ColumnTransformer([
        ("num", "passthrough", [c for c in features if c not in categorical]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ]).fit(resid_df[features])
    return fit_by_atm, resid_df, enc


def train_resid_model(resid_df, enc, key, hgb):
    """HGB на остатках ARIMA с гиперпараметрами hgb (dict). Возвращает обученную модель."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    features = FEATURES_SELECTED[key]
    X = enc.transform(resid_df[features])
    X = X.toarray() if hasattr(X, "toarray") else X
    model = HistGradientBoostingRegressor(max_iter=hgb.get("max_iter", 300),
                                          learning_rate=hgb.get("learning_rate", 0.08),
                                          max_depth=hgb.get("max_depth", 7),
                                          l2_regularization=hgb.get("l2_regularization", 1.0),
                                          random_state=RNG)
    return model.fit(X, resid_df["_resid"].values.astype(float))


def hybrid_1step_df(key, fit_by_atm, model, enc, split_df):
    """1-шаг гибрида на split: ARIMA(apply) + HGB-остатки. Возвращает DataFrame(date,atm_id,y_true,pred)."""
    ctx_target = TARGETS[key]
    features = FEATURES_SELECTED[key]
    split = split_df.sort_values(["atm_id", "date"]).reset_index(drop=True)
    X = enc.transform(split[features])
    X = X.toarray() if hasattr(X, "toarray") else X
    resid_pred = model.predict(X)
    recs = []
    for aid, g in split.groupby("atm_id", sort=True):
        if aid not in fit_by_atm:
            continue
        g = g.reset_index(drop=True)
        try:
            arima_1step = _one_step_arima(fit_by_atm[aid], g[ctx_target].values)
        except Exception:
            continue
        for j in range(len(g)):
            pred = float(arima_1step[j]) + float(resid_pred[g.index[j]])
            recs.append((g.loc[j, "date"], aid, float(g.loc[j, ctx_target]), max(pred, 0.0)))
    if not recs:
        return None
    return pd.DataFrame(recs, columns=["date", "atm_id", "y_true", "pred"])


def recursive_window_hybrid(key, fit_by_atm, model, enc, win_df):
    ctx_target = TARGETS[key]
    other = TARGETS["in"] if key == "out" else TARGETS["out"]
    features = FEATURES_SELECTED[key]

    win = win_df.sort_values("date").reset_index(drop=True)
    aid = int(win["atm_id"].iloc[0])
    if aid not in fit_by_atm:
        return None, None
    m = fit_by_atm[aid]
    _om = win.index[win["date"] == win["origin_date"]]
    origin_idx = int(_om[0]) if len(_om) else 0
    n = len(win)
    actual = win[ctx_target].astype(float).to_numpy()
    try:
        forecast = np.asarray(m.forecast(n)).ravel()   # многошаговый на всё окно
    except Exception:
        return None, None
    pred = np.full(n, np.nan)
    hold_cols = [c for c in features if c.startswith(f"{other}_") or c == "balance_lag_1"
                 or c in ("key_rate", "inflation", "non_cash_volume")]
    for j in range(origin_idx + 1, n):
        row = win.iloc[j].copy()
        for k in (1, 7, 14, 28):
            kp = j - k
            if kp < 0:
                row[f"{ctx_target}_lag_{k}"] = np.nan
            elif kp <= origin_idx:
                row[f"{ctx_target}_lag_{k}"] = actual[kp]
            else:
                row[f"{ctx_target}_lag_{k}"] = pred[kp]
        for w in (7, 14, 28):
            vals = [actual[t] if t <= origin_idx else pred[t] for t in range(max(j - w, 0), j)]
            row[f"{ctx_target}_rolling_mean_{w}"] = float(np.nanmean(vals)) if vals else np.nan
        for c in hold_cols:
            row[c] = win.iloc[origin_idx][c]
        X = enc.transform(pd.DataFrame([row])[features])
        X = X.toarray() if hasattr(X, "toarray") else X
        resid = float(model.predict(X)[0])
        pred[j] = max(0.0, float(forecast[j - origin_idx - 1]) + resid)
    return pred, actual


def run_hybrid(key, n_atm=None):
    t0 = time.time()
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.ensemble import HistGradientBoostingRegressor

    ctx_target = TARGETS[key]
    features = FEATURES_SELECTED[key]
    categorical = CATEGORICAL_SELECTED[key]
    lag_cols = LAG_COLS_SELECTED[key]

    train = load_split("train")
    val = load_split("val")
    test = load_split("test")

    hist = pd.concat([train, val], ignore_index=True)
    atm_ids = sorted(hist["atm_id"].unique())
    if n_atm is not None:
        atm_ids = atm_ids[:n_atm]

    # --- 1. Остатки ARIMA (train-часть) + модели ARIMA по ATM ---
    fit_by_atm = {}
    resid_rows = []
    n_skip = 0
    for ai, aid in enumerate(atm_ids):
        if (ai + 1) % 25 == 0:
            print(f"[{key}/{METHOD}] ARIMA fit ATM {ai + 1}/{len(atm_ids)}", flush=True)
        g = hist[hist["atm_id"] == aid].sort_values("date").copy()
        y = g[ctx_target].astype(float)
        if len(y) < 120:
            n_skip += 1
            continue
        try:
            m = _fit_arima(y)
        except Exception:
            n_skip += 1
            continue
        fit_by_atm[aid] = m
        g["_target"] = g[ctx_target]
        g["_fitted"] = np.asarray(m.fittedvalues).ravel()
        res = _residuals_train(g, g["_fitted"].values)
        if res is None:
            continue
        tr_g = g[g["date"] < VAL_START]
        for j, (_, r) in enumerate(tr_g.iterrows()):
            resid_rows.append({**r.drop(["_target", "_fitted"]).to_dict(),
                               "_resid": float(res[j])})
    if n_skip:
        print(f"[{key}/{METHOD}] ARIMA: пропущено ATM (мало истории/не сошёлся) = {n_skip}", flush=True)

    resid_df = pd.DataFrame(resid_rows)
    if len(resid_df) == 0:
        save_results(key, notes="не удалось подобрать ARIMA ни для одного ATM")
        print(f"[{key}/{METHOD}] нет остатков ARIMA"); return

    # --- 2. HGB на остатках (общие признаки, train-only) ---
    tr_res = resid_df.dropna(subset=lag_cols).copy()
    enc = ColumnTransformer([
        ("num", "passthrough", [c for c in features if c not in categorical]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    Xtr = enc.fit_transform(tr_res[features])
    Xtr = Xtr.toarray() if hasattr(Xtr, "toarray") else Xtr
    ytr = tr_res["_resid"].values.astype(float)
    model = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.08, max_depth=7,
        l2_regularization=1.0, random_state=RNG)
    model.fit(Xtr, ytr)
    print(f"[{key}/{METHOD}] HGB на остатках: train n={len(tr_res)}", flush=True)

    # --- 3. Прогноз на test: one-step ARIMA + HGB-остатки ---
    test = test.sort_values(["atm_id", "date"]).reset_index(drop=True)
    Xte = enc.transform(test[features])
    Xte = Xte.toarray() if hasattr(Xte, "toarray") else Xte
    resid_pred = model.predict(Xte)

    records = []
    te_group = test.groupby("atm_id", sort=True)
    for aid, g in te_group:
        if aid not in fit_by_atm:
            continue
        g = g.reset_index(drop=True)
        try:
            arima_1step = _one_step_arima(fit_by_atm[aid], g[ctx_target].values)
        except Exception:
            continue
        for j in range(len(g)):
            pred = float(arima_1step[j]) + float(resid_pred[g.index[j]])
            records.append((g.loc[j, "date"], aid,
                            float(g.loc[j, ctx_target]), max(pred, 0.0)))

    if not records:
        save_results(key, notes="нет прогнозов на test (ARIMA не сошёлся ни для одного ATM)")
        print(f"[{key}/{METHOD}] нет прогнозов"); return

    df = pd.DataFrame(records, columns=["date", "atm_id", "y_true", "pred"])
    save_preds(key, df, "1step")
    met = metrics(df["y_true"].values, df["pred"].values)

    # --- 3.1 Рекурсивный 7-дневный прогноз (WAPE7) — сопоставим с recursive_predict у ML ---
    res7 = None
    r7 = recursive_predict_hybrid(key, fit_by_atm, model, enc, test)
    if r7 is not None and len(r7):
        r7h = r7[r7["horizon"] == 7]
        save_preds(key, r7h, "recursive7")
        res7 = metrics(r7h["y_true"].values, r7h["pred"].values)
        print(f"[{key}/{METHOD}] recursive7 WAPE={res7['wape']} (n={res7['n']})")

    # --- 4. Метрики на val (для честного выбора/сравнения) ---
    v_records = []
    val = val.sort_values(["atm_id", "date"]).reset_index(drop=True)
    Xva = enc.transform(val[features])
    Xva = Xva.toarray() if hasattr(Xva, "toarray") else Xva
    resid_pred_val = model.predict(Xva)
    for aid, g in val.groupby("atm_id", sort=True):
        if aid not in fit_by_atm:
            continue
        g = g.reset_index(drop=True)
        try:
            arima_1step = _one_step_arima(fit_by_atm[aid], g[ctx_target].values)
        except Exception:
            continue
        for j in range(len(g)):
            pred = float(arima_1step[j]) + float(resid_pred_val[g.index[j]])
            v_records.append((g.loc[j, "date"], aid,
                              float(g.loc[j, ctx_target]), max(pred, 0.0)))
    met_val = metrics(np.array([r[2] for r in v_records]),
                      np.array([r[3] for r in v_records])) if v_records else None

    notes = ("Гибрид: ARIMA(период 7) на истории каждого ATM снимает линейную/сезонную компоненту, "
             "HGB доучивает остатки по общим признакам. ARIMA-часть даёт честный 1-шаг (apply, обновление "
             "состояния фактами), поэтому метрика сопоставима с 1-шагом ML/бейзлайнов. Рекурсивный 7-дневный "
             "прогноз (WAPE7): ARIMA-часть на горизонте идёт многошаговым forecast, HGB рекурсивно доучивает "
             "остатки. Стат-часть на train+val, ML-часть на train (остатки по train).")
    save_results(key, metrics_1step=met, metrics_1step_val=met_val,
                 metrics_recursive7=res7,
                 features=len(features), runtime_sec=round(time.time() - t0, 1),
                 notes=notes)
    print(f"[{key}/{METHOD}] 1-step WAPE={met['wape']} (n={met['n']})  "
          f"valWAPE={met_val['wape'] if met_val else '-'}  rec7={res7['wape'] if res7 else '-'}  "
          f"time={round(time.time()-t0,1)}s")


if __name__ == "__main__":
    keys = [a for a in sys.argv[1:] if a in TARGETS] or list(TARGETS)
    for k in keys:
        run_hybrid(k)