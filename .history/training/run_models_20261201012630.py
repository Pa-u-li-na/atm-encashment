#!/usr/bin/env python3
"""Единый файл обучения ВСЕХ методов для ДВУХ таргетов: Cash-Out (out) и Cash-In (in).

Методы: naive_1, naive_7, ETS, SARIMA, Linear(Ridge), RandomForest,
HistGradientBoosting, LightGBM, CatBoost, Prophet,
MLP (torch), гибрид ARIMA+HGB (реализация — training/run_hybrid.py).

В полном прогоне перебираемые методы (Linear, RandomForest, HistGradientBoosting, LightGBM,
CatBoost, гибрид ARIMA+HGB, MLP) проходят перебор по val: КАЖДАЯ комбинация
оценивается и логируется в
`hp_search.json` (полный набор метрик train/val/test + rec7-on-val). Лучшая модель/параметры
НЕ выбираются автоматически — выбор делается в analysis_results_new.ipynb, затем лучшая переобучается
через --only.

Запуск:
  python3 training/run_models.py            # все методы; перебор логирует все итерации в hp_search.json
  python3 training/run_models.py out in     # только указанные таргеты
  python3 training/run_models.py --only catboost --params '{"iterations": 400, "depth": 5}'
                                           # переобуч одной модели с параметрами (артефакт сохранится)
"""
from __future__ import annotations
import json, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from train_common import (load_split, metrics, METHODS, TARGETS,
                          FEATURES_SELECTED, CATEGORICAL_SELECTED,
                          LAG_COLS_SELECTED, model_dir)
from run_hybrid import (build_arima_resid, train_resid_model, hybrid_1step_df,
                        recursive_predict_hybrid)

RNG = 42

# Дефолтные гиперпараметры по методам (для воспроизводимости).
DEFAULT_PARAMS = {
    "linear": {"alpha": 1.0},
    "random_forest": {"n_estimators": 200, "max_depth": 12},
    "hist_gradient_boosting": {"max_iter": 300, "learning_rate": 0.08, "max_depth": 7, "l2_regularization": 1.0},
    "lightgbm": {"n_estimators": 300, "learning_rate": 0.08, "max_depth": 7},
    "catboost": {"iterations": 300, "learning_rate": 0.08, "depth": 7},
    "hybrid_arima_ml": {"max_iter": 300, "learning_rate": 0.08, "max_depth": 7, "l2_regularization": 1.0},
    "mlp_torch": {"hidden_1": 64, "hidden_2": 32, "epochs": 8, "lr": 1e-3, "batch": 4096},
}
NAIVE_PARAMS = {"naive_1": {"k": 1}, "naive_7": {"k": 7}}
ETS_PARAMS = {"trend": "add", "seasonal": "add", "seasonal_periods": 7}
SARIMA_PARAMS = {"order": [1, 0, 0], "seasonal_order": [1, 0, 0, 7]}
PROPHET_PARAMS = {"daily_seasonality": False, "weekly_seasonality": True,
                  "yearly_seasonality": True, "interval_width": 0.8}

# Лёгкий перебор гиперпараметров по val (выполняется в полном прогоне run_models.py).
# Каждая комбинация логируется в hp_search.json; лучшая НЕ выбирается автоматически.
TUNE_GRID = {
    "hist_gradient_boosting": [
        {"max_iter": 300, "learning_rate": 0.08, "max_depth": 7, "l2_regularization": 1.0},
        {"max_iter": 400, "learning_rate": 0.04, "max_depth": 6, "l2_regularization": 5.0},
    ],
    "lightgbm": [
        {"n_estimators": 300, "learning_rate": 0.08, "max_depth": 7},
        {"n_estimators": 400, "learning_rate": 0.05, "max_depth": 5, "num_leaves": 63},
    ],
    "catboost": [
        {"iterations": 300, "learning_rate": 0.08, "depth": 7},
        {"iterations": 400, "learning_rate": 0.05, "depth": 5, "l2_leaf_reg": 5.0},
    ],
    "hybrid_arima_ml": [
        {"max_iter": 300, "learning_rate": 0.08, "max_depth": 7, "l2_regularization": 1.0},
        {"max_iter": 400, "learning_rate": 0.05, "max_depth": 6, "l2_regularization": 5.0},
    ],
    "linear": [
        {"alpha": 0.01}, {"alpha": 0.1}, {"alpha": 1.0}, {"alpha": 10.0}, {"alpha": 100.0},
    ],
    "random_forest": [
        {"n_estimators": 200, "max_depth": 12},
        {"n_estimators": 400, "max_depth": 20},
        {"n_estimators": 300, "max_depth": 12},
        {"n_estimators": 500, "max_depth": None},
    ],
    "mlp_torch": [
        {"hidden_1": 64, "hidden_2": 32, "epochs": 8, "lr": 1e-3, "batch": 4096},
        {"hidden_1": 128, "hidden_2": 64, "epochs": 12, "lr": 1e-3, "batch": 4096},
        {"hidden_1": 64, "hidden_2": 32, "epochs": 16, "lr": 5e-4, "batch": 8192},
        {"hidden_1": 128, "hidden_2": 64, "epochs": 16, "lr": 5e-4, "batch": 8192},
    ],
}


def save_results(key, method, **kw):
    d = model_dir(key, method)
    base = dict(method=method, target=key, target_col=TARGETS[key],
                family=METHODS[method]["family"],
                label=METHODS[method]["label"], seed=RNG, params=None,
                metrics_1step=None, metrics_recursive7=None, features=None,
                runtime_sec=None, notes="")
    base.update({k: v for k, v in kw.items() if v is not None})
    (d / "results.json").write_text(json.dumps(base, ensure_ascii=False, indent=2),
                                    encoding="utf-8")


def save_preds(key, method, df, tag):
    if df is None or len(df) == 0:
        return
    df = df[["date", "atm_id", "y_true", "pred"]].rename(columns={"pred": "y_pred"})
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df.to_csv(model_dir(key, method) / f"predictions_{tag}.csv", index=False)


def save_artifact(key, method, model, enc, scaler=None):
    """Сохранить обученную модель + кодировщик (+ скейлер для Linear) в model_dir."""
    import joblib
    d = model_dir(key, method)
    if method == "lightgbm":
        model.booster_.save_model(str(d / "model.txt"))
    elif method == "catboost":
        model.save_model(str(d / "model.cbm"))
    else:
        joblib.dump(model, d / "model.joblib")
    joblib.dump(enc, d / "enc.joblib")
    if scaler is not None:
        joblib.dump(scaler, d / "scaler.joblib")


def build_model(method, params):
    """Собрать модель метода с гиперпараметрами params (дефолты — если ключа нет)."""
    p = params or {}
    if method == "linear":
        from sklearn.linear_model import Ridge
        return Ridge(alpha=p.get("alpha", 1.0))
    if method == "random_forest":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=p.get("n_estimators", 200),
                                     max_depth=p.get("max_depth", 12),
                                     n_jobs=-1, random_state=RNG)
    if method == "hist_gradient_boosting":
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(max_iter=p.get("max_iter", 300),
                                             learning_rate=p.get("learning_rate", 0.08),
                                             max_depth=p.get("max_depth", 7),
                                             l2_regularization=p.get("l2_regularization", 1.0),
                                             random_state=RNG)
    if method == "lightgbm":
        import lightgbm as lgb
        return lgb.LGBMRegressor(n_estimators=p.get("n_estimators", 300),
                                 learning_rate=p.get("learning_rate", 0.08),
                                 max_depth=p.get("max_depth", 7),
                                 num_leaves=p.get("num_leaves", 31),
                                 random_state=RNG, verbose=-1)
    if method == "catboost":
        import catboost as cb
        return cb.CatBoostRegressor(iterations=p.get("iterations", 300),
                                    learning_rate=p.get("learning_rate", 0.08),
                                    depth=p.get("depth", 7),
                                    l2_leaf_reg=p.get("l2_leaf_reg", 3.0),
                                    random_state=RNG, verbose=0, allow_writing_files=False)
    raise ValueError(f"нет сборки модели для метода {method}")


class Ctx:
    """Контекст таргета: целев. колонка, признаки, категориальные, лаги."""
    def __init__(self, key):
        self.key = key
        self.target = TARGETS[key]
        self.lag1 = f"{self.target}_lag_1"
        self.features = FEATURES_SELECTED[key]
        self.categorical = CATEGORICAL_SELECTED[key]
        self.lag_cols = LAG_COLS_SELECTED[key]
        self.train = load_split("train")
        self.val = load_split("val")
        self.test = load_split("test")


def make_enc(ctx):
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder
    num_cols = [c for c in ctx.features if c not in ctx.categorical]
    return ColumnTransformer([
        ("num", "passthrough", num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ctx.categorical),
    ])


def encode(enc, X):
    X = enc.transform(X)
    return X.toarray() if hasattr(X, "toarray") else X


def run_naive(ctx, k):
    m = f"naive_{k}"
    test = ctx.test.copy()
    test["pred"] = test[f"{ctx.target}_lag_{k}"]
    ok = test["pred"].notna()
    met = metrics(test.loc[ok, ctx.target].values, test.loc[ok, "pred"].values)
    val = ctx.val.copy(); val["pred"] = val[f"{ctx.target}_lag_{k}"]
    okv = val["pred"].notna()
    met_val = metrics(val.loc[okv, ctx.target].values, val.loc[okv, "pred"].values)
    save_preds(ctx.key, m, test[ok][["date", "atm_id", ctx.target, "pred"]]
               .rename(columns={ctx.target: "y_true"}), "1step")
    res = {"params": NAIVE_PARAMS[m], "metrics_1step": met, "metrics_1step_val": met_val,
           "runtime_sec": round(time.time() - _t0, 1),
           "notes": f"1-шаг: прогноз = значение {k} день(-ей) назад."}
    if k == 7:
        res["metrics_recursive7"] = met
        res["notes"] = "7-дневный (сезонный) бейзлайн: прогноз = неделя назад."
    save_results(ctx.key, m, **res)
    print(f"[{ctx.key}/{m}] 1-step WAPE={met['wape']}")


def run_statistical(ctx, method, sample_step=15, n_atm=12):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    sample = ctx.test["atm_id"].unique()[::sample_step][:n_atm] 
    hist = pd.concat([ctx.train, ctx.val])
    recs = []
    skipped = 0
    for aid in sample:
        tr = hist[hist["atm_id"] == aid].sort_values("date")
        te = ctx.test[ctx.test["atm_id"] == aid].sort_values("date")
        ytr = tr[ctx.target].astype(float)
        if len(ytr) < 120 or len(te) == 0:
            skipped += 1
            continue
        try:
            if method == "ets":
                model = ExponentialSmoothing(ytr, trend="add", seasonal="add",
                                             seasonal_periods=7).fit()
            else:
                model = SARIMAX(ytr, order=(1, 0, 0), seasonal_order=(1, 0, 0, 7)).fit(disp=False)
            pred = model.forecast(len(te))
            for dt, yt, p in zip(te["date"], te[ctx.target], pred):
                recs.append((dt, aid, float(yt), float(p)))
        except Exception as e:
            skipped += 1
            if skipped <= 3:
                print(f"  [warn] {ctx.key}/{method} atm {aid}: fit не сошёлся ({type(e).__name__}) — пропуск")
    if skipped:
        print(f"  [warn] {ctx.key}/{method}: пропущено ATM с ошибками fit = {skipped}/{len(sample)}")
    if not recs:
        save_results(ctx.key, method, params=ETS_PARAMS if method == "ets" else SARIMA_PARAMS,
                     notes="не удалось подобрать ни одного ATM")
        print(f"[{ctx.key}/{method}] нет результатов"); return
    df = pd.DataFrame(recs, columns=["date", "atm_id", "y_true", "pred"])
    save_preds(ctx.key, method, df, "1step")
    
    met = metrics(df["y_true"].values, df["pred"].values)
    save_results(ctx.key, method, params=ETS_PARAMS if method == "ets" else SARIMA_PARAMS,
                 metrics_holdout=met,
                 forecast_type="multistep_holdout",
                 runtime_sec=round(time.time() - _t0, 1),
                 notes=f"подмножество {df['atm_id'].nunique()} ATM (унивариантные модели на каждом); "
                       "ОДИН многошаговый прогноз на весь holdout (~305 дней), НЕ 1-шаг.")
    print(f"[{ctx.key}/{method}] holdout-multistep WAPE={met['wape']} (n={len(df)})")


def run_prophet(ctx, sample_step=15, n_atm=12):
    from prophet import Prophet
    sample = ctx.test["atm_id"].unique()[::sample_step][:n_atm]
    hist = pd.concat([ctx.train, ctx.val])
    recs = []
    skipped = 0
    for aid in sample:
        tr = hist[hist["atm_id"] == aid].sort_values("date")
        te = ctx.test[ctx.test["atm_id"] == aid].sort_values("date")
        ytr = tr[["date", ctx.target]].rename(columns={ctx.target: "y"})
        ytr["ds"] = pd.to_datetime(ytr["date"])
        ytr = ytr[["ds", "y"]]
        if len(ytr) < 120 or len(te) == 0:
            skipped += 1
            continue
        try:
            model = Prophet(**PROPHET_PARAMS)
            model.fit(ytr)
            future = model.make_future_dataframe(periods=len(te), include_history=False)
            fc = model.predict(future)["yhat"]
            for dt, yt, p in zip(te["date"], te[ctx.target], fc):
                recs.append((dt, aid, float(yt), float(p)))
        except Exception:
            skipped += 1
    if skipped:
        print(f"  [warn] {ctx.key}/prophet: пропущено ATM с ошибками fit = {skipped}/{len(sample)}")
    if not recs:
        save_results(ctx.key, "prophet", params=PROPHET_PARAMS,
                     notes="не удалось подобрать Prophet ни для одного ATM")
        print(f"[{ctx.key}/prophet] нет результатов"); return
    df = pd.DataFrame(recs, columns=["date", "atm_id", "y_true", "pred"])
    save_preds(ctx.key, "prophet", df, "1step")
    met = metrics(df["y_true"].values, df["pred"].values)
    save_results(ctx.key, "prophet", params=PROPHET_PARAMS, metrics_holdout=met,
                 forecast_type="multistep_holdout",
                 runtime_sec=round(time.time() - _t0, 1),
                 notes=f"подмножество {df['atm_id'].nunique()} ATM (унивариантная модель на каждом); "
                       "ОДИН многошаговый прогноз на весь holdout (~305 дней), НЕ 1-шаг.")
    print(f"[{ctx.key}/prophet] holdout-multistep WAPE={met['wape']} (n={len(df)})")


def run_fit(ctx, method, params, save_model=False):
    train = ctx.train.dropna(subset=ctx.lag_cols).copy()
    test = ctx.test.dropna(subset=ctx.lag_cols).copy()
    val = ctx.val.dropna(subset=ctx.lag_cols).copy()
    enc = make_enc(ctx).fit(train[ctx.features])
    Xtr, ytr = encode(enc, train[ctx.features]), train[ctx.target].values.astype(float)
    Xte, yte = encode(enc, test[ctx.features]), test[ctx.target].values.astype(float)
    Xva, yva = encode(enc, val[ctx.features]), val[ctx.target].values.astype(float)
    scaler = None
    if method == "linear":
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler(); Xtr = scaler.fit_transform(Xtr)
        Xte = scaler.transform(Xte); Xva = scaler.transform(Xva)
        model = build_model(method, params).fit(Xtr, np.log1p(ytr))
        p1 = np.maximum(0.0, np.expm1(model.predict(Xte)))
        pva = np.maximum(0.0, np.expm1(model.predict(Xva)))
    else:
        model = build_model(method, params).fit(Xtr, ytr)
        p1 = model.predict(Xte)
        pva = model.predict(Xva)
    met1 = metrics(yte, p1)
    met_val = metrics(yva, pva)
    save_preds(ctx.key, method, pd.DataFrame({"date": test["date"], "atm_id": test["atm_id"],
                                              "y_true": yte, "pred": p1}), "1step")
    res7 = None
    if method in ("hist_gradient_boosting", "random_forest",
                  "lightgbm", "catboost"):
        r7 = recursive_predict(ctx, model, enc)
        if r7 is not None and len(r7):
            r7h = r7[r7["horizon"] == 7]
            save_preds(ctx.key, method, r7h, "recursive7")
            res7 = metrics(r7h["y_true"].values, r7h["pred"].values)
    if save_model:
        save_artifact(ctx.key, method, model, enc, scaler)
    save_results(ctx.key, method, params=params, metrics_1step=met1, metrics_1step_val=met_val,
                 metrics_recursive7=res7,
                 features=len(ctx.features), runtime_sec=round(time.time() - _t0, 1),
                 notes="1-шаг + рекурсивный 7-дневный прогноз; признаков: "
                       f"{len(ctx.features)} (числовые+категориальные OHE).")
    print(f"[{ctx.key}/{method}] 1-step WAPE={met1['wape']}  valWAPE={met_val['wape']}  rec7="
          f"{res7['wape'] if res7 else '-'}")


def write_hp_search(key, method, trials):
    (model_dir(key, method) / "hp_search.json").write_text(
        json.dumps({"method": method, "target": key, "metric": "val_wape",
                    "trials": trials}, ensure_ascii=False, indent=2), encoding="utf-8")


def run_tune(ctx, method):
    """Лёгкий перебор по val: каждая комбинация оценивается и логируется в hp_search.json.
    Лучшая НЕ выбирается автоматически — решение принимается в ноутбуке, затем переобучение через --only."""
    if method == "hybrid_arima_ml":
        run_tune_hybrid(ctx)
        return
    if method == "mlp_torch":
        run_tune_mlp(ctx)
        return
    train = ctx.train.dropna(subset=ctx.lag_cols).copy()
    val = ctx.val.dropna(subset=ctx.lag_cols).copy()
    test = ctx.test.dropna(subset=ctx.lag_cols).copy()
    enc = make_enc(ctx).fit(train[ctx.features])
    Xtr = encode(enc, train[ctx.features]); ytr = train[ctx.target].values.astype(float)
    Xva = encode(enc, val[ctx.features]); yva = val[ctx.target].values.astype(float)
    Xte = encode(enc, test[ctx.features]); yte = test[ctx.target].values.astype(float)
    # Linear обучается на log1p-таргете со стандартизацией (как в run_fit)
    if method == "linear":
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler().fit(Xtr)
        Xtr = scaler.transform(Xtr); Xva = scaler.transform(Xva); Xte = scaler.transform(Xte)
        ytr = np.log1p(ytr); yva = np.log1p(yva); yte = np.log1p(yte)
    trials = []
    for cand in TUNE_GRID[method]:
        model = build_model(method, cand).fit(Xtr, ytr)
        if method == "linear":
            ptr = np.maximum(0.0, np.expm1(model.predict(Xtr)))
            pva = np.maximum(0.0, np.expm1(model.predict(Xva)))
            pte = np.maximum(0.0, np.expm1(model.predict(Xte)))
        else:
            ptr = np.maximum(0.0, model.predict(Xtr))
            pva = np.maximum(0.0, model.predict(Xva))
            pte = np.maximum(0.0, model.predict(Xte))
        mtr = metrics(np.expm1(ytr), ptr) if method == "linear" else metrics(ytr, ptr)
        mva = metrics(np.expm1(yva), pva) if method == "linear" else metrics(yva, pva)
        mte = metrics(np.expm1(yte), pte) if method == "linear" else metrics(yte, pte)
        r7v = None
        if method in ("hist_gradient_boosting", "lightgbm", "catboost", "random_forest"):
            r7 = _recursive_predict(ctx, model, enc, ctx.val, H=7)
            if r7 is not None and len(r7):
                r7h = r7[r7["horizon"] == 7]
                r7v = metrics(r7h["y_true"].values, r7h["pred"].values)["wape"]
        trials.append({"params": cand, "train": mtr, "val": mva, "test": mte,
                       "rec7_val_wape": r7v})
        print(f"  [tune {ctx.key}/{method}] {cand} -> "
              f"trainW={mtr['wape']} valW={mva['wape']} testW={mte['wape']} "
              f"rec7val={r7v if r7v is not None else '-'}")
    write_hp_search(ctx.key, method, trials)


def run_tune_hybrid(ctx):
    hist = pd.concat([ctx.train, ctx.val], ignore_index=True)
    built = build_arima_resid(ctx.key, hist)
    if built is None:
        print(f"  [tune {ctx.key}/hybrid_arima_ml] нет ARIMA-остатков — пропуск")
        return
    fit_by_atm, resid_df, enc = built
    trials = []
    for cand in TUNE_GRID["hybrid_arima_ml"]:
        model = train_resid_model(resid_df, enc, ctx.key, cand)
        tr_df = hybrid_1step_df(ctx.key, fit_by_atm, model, enc, ctx.train)
        vdf = hybrid_1step_df(ctx.key, fit_by_atm, model, enc, ctx.val)
        tdf = hybrid_1step_df(ctx.key, fit_by_atm, model, enc, ctx.test)

        def _m(df):
            return metrics(df["y_true"].values, df["pred"].values) if df is not None and len(df) else None
        mtr, mva, mte = _m(tr_df), _m(vdf), _m(tdf)
        r7v = None
        r7 = recursive_predict_hybrid(ctx.key, fit_by_atm, model, enc, ctx.val)
        if r7 is not None and len(r7):
            r7h = r7[r7["horizon"] == 7]
            r7v = metrics(r7h["y_true"].values, r7h["pred"].values)["wape"]
        trials.append({"params": cand, "train": mtr, "val": mva, "test": mte,
                       "rec7_val_wape": r7v})
        print(f"  [tune {ctx.key}/hybrid_arima_ml] {cand} -> "
              f"trainW={mtr['wape'] if mtr else '-'} valW={mva['wape'] if mva else '-'} "
              f"testW={mte['wape'] if mte else '-'} rec7val={r7v if r7v is not None else '-'}")
    write_hp_search(ctx.key, "hybrid_arima_ml", trials)


def run_hybrid_fit(ctx, params, save_model=False):
    """Переобуч гибрида с параметрами params (+ rec7, артефакт) — используется через --only."""
    hist = pd.concat([ctx.train, ctx.val], ignore_index=True)
    built = build_arima_resid(ctx.key, hist)
    if built is None:
        save_results(ctx.key, "hybrid_arima_ml", params=params, notes="не удалось подобрать ARIMA")
        print(f"[{ctx.key}/hybrid_arima_ml] нет ARIMA-остатков"); return
    fit_by_atm, resid_df, enc = built
    model = train_resid_model(resid_df, enc, ctx.key, params)
    tdf = hybrid_1step_df(ctx.key, fit_by_atm, model, enc, ctx.test)
    if tdf is None or len(tdf) == 0:
        save_results(ctx.key, "hybrid_arima_ml", params=params, notes="нет прогнозов на test")
        print(f"[{ctx.key}/hybrid_arima_ml] нет прогнозов"); return
    save_preds(ctx.key, "hybrid_arima_ml", tdf, "1step")
    met1 = metrics(tdf["y_true"].values, tdf["pred"].values)
    vdf = hybrid_1step_df(ctx.key, fit_by_atm, model, enc, ctx.val)
    met_val = metrics(vdf["y_true"].values, vdf["pred"].values) if vdf is not None else None
    res7 = None
    r7 = recursive_predict_hybrid(ctx.key, fit_by_atm, model, enc, ctx.test)
    if r7 is not None and len(r7):
        r7h = r7[r7["horizon"] == 7]
        save_preds(ctx.key, "hybrid_arima_ml", r7h, "recursive7")
        res7 = metrics(r7h["y_true"].values, r7h["pred"].values)
    if save_model:
        import joblib
        joblib.dump({"fit_by_atm": fit_by_atm, "model": model, "enc": enc},
                    model_dir(ctx.key, "hybrid_arima_ml") / "hybrid.joblib")
    save_results(ctx.key, "hybrid_arima_ml", params=params, metrics_1step=met1,
                 metrics_1step_val=met_val, metrics_recursive7=res7,
                 features=len(ctx.features), runtime_sec=round(time.time() - _t0, 1),
                 notes="Гибрид: ARIMA на истории ATM + HGB на остатках (1-шаг + рекурсивный 7-дн).")
    print(f"[{ctx.key}/hybrid_arima_ml] 1-step WAPE={met1['wape']}  "
          f"valWAPE={met_val['wape'] if met_val else '-'}  rec7={res7['wape'] if res7 else '-'}")


def recursive_predict(ctx, model, enc, H=7):
    return _recursive_predict(ctx, model, enc, ctx.test, H=H)


def _recursive_predict(ctx, model, enc, df, H=7):
    test = df.dropna(subset=ctx.lag_cols).copy()
    test = test.sort_values(["atm_id", "date"]).reset_index(drop=True)

    target = ctx.target
    other = "requested_cash_in" if target == "requested_cash_out" else "requested_cash_out"
    lag_cols = [f"{target}_lag_{k}" for k in (1, 7, 14, 28)]
    roll_cols = [f"{target}_rolling_mean_{k}" for k in (7, 14, 28)]
    MIN_LAG = 28  
    hold_cols = [c for c in ctx.features
                 if c.startswith(f"{other}_") or c == "balance_lag_1"
                 or c in ("key_rate", "inflation", "non_cash_volume")]

    records = []
    for aid, g in test.groupby("atm_id", sort=True):
        g = g.sort_values("date").reset_index(drop=True)
        dates = list(g["date"])
        actual = np.asarray(g[target].astype(float), dtype=float)
        n = len(dates)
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
                        row[f"{target}_lag_{lag}"] = np.nan
                    elif kp <= i:
                        row[f"{target}_lag_{lag}"] = actual[kp]
                    else:
                        row[f"{target}_lag_{lag}"] = pred[kp - i - 1][i]
                for win in (7, 14, 28):
                    vals = [actual[t] if t <= i else pred[t - i - 1][i]
                            for t in range(max(j - win, 0), j)]
                    row[f"{target}_rolling_mean_{win}"] = float(np.nanmean(vals)) if vals else np.nan
                for c in hold_cols:
                    row[c] = g.iloc[i][c]
                rows_idx.append(i)
                row_list.append(row)
            if not row_list:
                continue
            X = enc.transform(pd.DataFrame(row_list)[ctx.features])
            X = X.toarray() if hasattr(X, "toarray") else X
            P = np.maximum(0.0, model.predict(X))
            for ii, p in zip(rows_idx, P):
                pred[s - 1][ii] = float(p)
                records.append((dates[ii + s], aid, float(actual[ii + s]), float(p), s))
    if not records:
        return None
    return pd.DataFrame(records, columns=["date", "atm_id", "y_true", "pred", "horizon"])


def run_tune_mlp(ctx):
    """Перебор MLP по val: каждая конфигурация логируется в hp_search.json (полный набор метрик)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder
    import torch, torch.nn as nn
    torch.manual_seed(RNG); np.random.seed(RNG)
    train = ctx.train.dropna(subset=ctx.lag_cols).copy()
    test = ctx.test.dropna(subset=ctx.lag_cols).copy()
    val = ctx.val.dropna(subset=ctx.lag_cols).copy()
    num_cols = [c for c in ctx.features if c not in ctx.categorical]
    enc = ColumnTransformer([("num", "passthrough", num_cols),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), ctx.categorical)])
    Xtr = enc.fit_transform(train[ctx.features]); Xte = enc.transform(test[ctx.features])
    Xva = enc.transform(val[ctx.features])
    Xtr = Xtr.toarray() if hasattr(Xtr, "toarray") else Xtr
    Xte = Xte.toarray() if hasattr(Xte, "toarray") else Xte
    Xva = Xva.toarray() if hasattr(Xva, "toarray") else Xva
    ytr = train[ctx.target].values.astype("float32"); yte = test[ctx.target].values.astype("float32")
    yva = val[ctx.target].values.astype("float32")
    nf = Xtr.shape[1]
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32); Xte_t = torch.tensor(Xte, dtype=torch.float32)
    Xva_t = torch.tensor(Xva, dtype=torch.float32)
    Ytr_t = torch.tensor(ytr).view(-1, 1)
    trials = []
    for cand in TUNE_GRID["mlp_torch"]:
        model = nn.Sequential(nn.Linear(nf, cand["hidden_1"]), nn.ReLU(),
                              nn.Linear(cand["hidden_1"], cand["hidden_2"]), nn.ReLU(),
                              nn.Linear(cand["hidden_2"], 1))
        opt = torch.optim.Adam(model.parameters(), lr=cand["lr"]); lossf = nn.MSELoss()
        n, bs = len(Xtr_t), cand["batch"]
        model.train()
        for _ in range(cand["epochs"]):
            perm = torch.randperm(n)
            for i in range(0, n, bs):
                idx = perm[i:i + bs]; opt.zero_grad()
                lossf(model(Xtr_t[idx]), Ytr_t[idx]).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            ptr = np.maximum(0.0, model(Xtr_t).view(-1).numpy())
            pva = np.maximum(0.0, model(Xva_t).view(-1).numpy())
            pte = np.maximum(0.0, model(Xte_t).view(-1).numpy())
        mtr = metrics(ytr, ptr); mva = metrics(yva, pva); mte = metrics(yte, pte)
        trials.append({"params": cand, "train": mtr, "val": mva, "test": mte, "rec7_val_wape": None})
        print(f"  [tune {ctx.key}/mlp_torch] {cand} -> "
              f"trainW={mtr['wape']} valW={mva['wape']} testW={mte['wape']} rec7val=-")
    write_hp_search(ctx.key, "mlp_torch", trials)


def run_mlp(ctx, params=None, save_model=False):
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder
    import torch, torch.nn as nn
    torch.manual_seed(RNG)
    params = params or DEFAULT_PARAMS["mlp_torch"]
    train = ctx.train.dropna(subset=ctx.lag_cols).copy()
    test = ctx.test.dropna(subset=ctx.lag_cols).copy()
    val = ctx.val.dropna(subset=ctx.lag_cols).copy()
    num_cols = [c for c in ctx.features if c not in ctx.categorical]
    enc = ColumnTransformer([("num", "passthrough", num_cols),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), ctx.categorical)])
    Xtr = enc.fit_transform(train[ctx.features]); Xte = enc.transform(test[ctx.features])
    Xva = enc.transform(val[ctx.features])
    Xtr = Xtr.toarray() if hasattr(Xtr, "toarray") else Xtr
    Xte = Xte.toarray() if hasattr(Xte, "toarray") else Xte
    Xva = Xva.toarray() if hasattr(Xva, "toarray") else Xva
    ytr = train[ctx.target].values.astype("float32"); yte = test[ctx.target].values.astype("float32")
    yva = val[ctx.target].values.astype("float32")
    nf = Xtr.shape[1]
    model = nn.Sequential(nn.Linear(nf, params["hidden_1"]), nn.ReLU(),
                          nn.Linear(params["hidden_1"], params["hidden_2"]), nn.ReLU(),
                          nn.Linear(params["hidden_2"], 1))
    opt = torch.optim.Adam(model.parameters(), lr=params["lr"]); lossf = nn.MSELoss()
    Xt, yt = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr).view(-1, 1)
    n, bs = len(Xt), params["batch"]
    model.train()
    for _ in range(params["epochs"]):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]; opt.zero_grad()
            lossf(model(Xt[idx]), yt[idx]).backward(); opt.step()
    model.eval()
    with torch.no_grad():
        p = np.maximum(0.0, model(torch.tensor(Xte, dtype=torch.float32)).view(-1).numpy())
        pva = np.maximum(0.0, model(torch.tensor(Xva, dtype=torch.float32)).view(-1).numpy())
    met1 = metrics(yte, p)
    met_val = metrics(yva, pva)
    save_preds(ctx.key, "mlp_torch", pd.DataFrame({"date": test["date"], "atm_id": test["atm_id"],
                                                   "y_true": yte, "pred": p}), "1step")
    if save_model:
        import joblib
        joblib.dump(enc, model_dir(ctx.key, "mlp_torch") / "enc.joblib")
        torch.save(model.state_dict(), model_dir(ctx.key, "mlp_torch") / "model.pt")
    save_results(ctx.key, "mlp_torch", params=params, metrics_1step=met1, metrics_1step_val=met_val,
                 features=len(ctx.features), runtime_sec=round(time.time() - _t0, 1),
                 notes="MLP 2 скрытых слоя, 1-шаг.")
    print(f"[{ctx.key}/mlp_torch] 1-step WAPE={met1['wape']}  valWAPE={met_val['wape']}")


def train_target(ctx, only=None, params=None):
    np.random.seed(RNG)
    import torch
    torch.manual_seed(RNG)
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)

    # В полном прогоне перебираемые методы (boosted + гибрид) проходят лёгкий перебор по val и пишут
    # hp_search.json (все комбинации с метриками); лучшая НЕ выбирается. Артефакт модели сохраняется
    # ТОЛЬКО при переобучении выбранной модели через --only.
    refit = only is not None
    order = ["naive_1", "naive_7", "ets", "sarima", "linear", "random_forest",
             "hist_gradient_boosting", "lightgbm", "catboost",
             "hybrid_arima_ml", "prophet", "mlp_torch"]
    for m in order:
        if only and m != only:
            continue
        if m == "naive_1":
            run_naive(ctx, 1)
        elif m == "naive_7":
            run_naive(ctx, 7)
        elif m == "ets":
            run_statistical(ctx, "ets")
        elif m == "sarima":
            run_statistical(ctx, "sarima")
        elif m == "prophet":
            run_prophet(ctx)
        elif only is None and m in TUNE_GRID:
            run_tune(ctx, m)
        else:
            mp = (params or DEFAULT_PARAMS[m]) if (only and m == only) else DEFAULT_PARAMS[m]
            if m == "hybrid_arima_ml":
                run_hybrid_fit(ctx, mp, save_model=refit)
            elif m == "mlp_torch":
                run_mlp(ctx, mp, save_model=refit)
            else:
                run_fit(ctx, m, mp, save_model=refit)
    print(f"=== ТАРГЕТ {ctx.key} ({ctx.target}) — ГОТОВО ===")


def main():
    global _t0
    keys = [a for a in sys.argv[1:] if a in TARGETS] or list(TARGETS)
    only = None
    params = None
    if "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1]
        if "--params" in sys.argv:
            params = json.loads(sys.argv[sys.argv.index("--params") + 1])
    for key in keys:
        _t0 = time.time()
        print(f"\n########## ОБУЧЕНИЕ ТАРГЕТА: {key} ({TARGETS[key]}) ##########")
        train_target(Ctx(key), only=only, params=params)


if __name__ == "__main__":
    main()