"""Генератор синтетических данных ATM-инкассации (v2).

Исправленные недочёты по сравнению с первой версией архива:
  1. Неполнота/неравномерность истории (новые ATM, короткая история).
  2. Перемещения ATM между точками установки (atm_location_history).
  3. Простои/инциденты, влияющие на исполненные операции и остатки
     (запрошенный vs исполненный спрос, unserved, is_available).
  4. Выбросы и тяжёлые хвосты (логнормальный шум, вариация CV между ATM).
  5. Вариация недельных профилей по типам локаций и волатильности.
  6. Разнообразие нарядов по типам и статусам.
  7. Разбивка операций по номиналам (denomination).
  8. Влияние внешних факторов (праздники по локациям, макро-тренд,
     события/погода) на генерацию спроса.
  9. Согласованный баланс остатков (99.9%+ сходимость) и честные признаки.

ВСЕ ДАННЫЕ — СИНТЕТИЧЕСКИЕ.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import yaml
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parent

# --------------------------------------------------------------------------- #
# Утилиты
# --------------------------------------------------------------------------- #
def load_cfg(path=ROOT / "config.yaml") -> Dict:
    with open(path) as f:
        return yaml.safe_load(f)


def round_up_to(x: np.ndarray, step: float) -> np.ndarray:
    return np.ceil(np.maximum(x, 0) / step) * step


# --------------------------------------------------------------------------- #
# Календарь и внешние данные
# --------------------------------------------------------------------------- #
def gen_calendar_day(dates: pd.DatetimeIndex, holidays: List[str]) -> pd.DataFrame:
    cal = pd.DataFrame({"date": dates})
    cal["day_of_week"] = cal["date"].dt.dayofweek
    cal["month"] = cal["date"].dt.month
    cal["year"] = cal["date"].dt.year
    cal["day_of_month"] = cal["date"].dt.day
    cal["week_of_month"] = (cal["date"].dt.day - 1) // 7 + 1
    cal["is_weekend"] = cal["day_of_week"].isin([5, 6]).astype(int)
    cal["is_holiday"] = cal["date"].isin(pd.to_datetime(holidays)).astype(int)
    cal["doy"] = cal["date"].dt.dayofyear
    return cal


def gen_macro_daily(dates: pd.DatetimeIndex, rng) -> pd.DataFrame:
    n = len(dates)
    t = np.arange(n)
    key_rate = 16.0 - 0.5 * np.sin(2 * np.pi * t / 365) + rng.normal(0, 0.05, n)
    usd = 90 + 8 * np.sin(2 * np.pi * t / 400) + rng.normal(0, 0.6, n)
    eur = usd * 1.08 + rng.normal(0, 0.5, n)
    inflation = 7.0 - 0.3 * t / n + rng.normal(0, 0.08, n)
    return pd.DataFrame({
        "date": dates, "key_rate": key_rate.round(2),
        "usd_rate": usd.round(2), "eur_rate": eur.round(2),
        "inflation": inflation.round(2),
    })


def gen_noncash_daily(dates: pd.DatetimeIndex, rng) -> pd.DataFrame:
    n = len(dates)
    t = np.arange(n)
    # медленный структурный рост безнала + сезонность
    base = 1e6 * (1 + 0.00035 * t) * (1 + 0.05 * np.sin(2 * np.pi * (t - 90) / 365))
    return pd.DataFrame({
        "date": dates,
        "non_cash_volume": (base + rng.normal(0, 2e4, n)).round(0),
        "m0": (4e9 * (1 + 0.0001 * t)).round(0),
        "m1": (18e9 * (1 + 0.0002 * t)).round(0),
    })


# --------------------------------------------------------------------------- #
# Справочники
# --------------------------------------------------------------------------- #
LOCATION_TYPES = [
    ("residential", "Жилой район"),
    ("business", "Бизнес-центр"),
    ("mall", "Торговый центр"),
    ("resort", "Курортная зона"),
    ("branch", "Отделение банка"),
    ("transport", "Транспортный узел"),
    ("university", "Университет"),
    ("industrial", "Промышленная зона"),
]


def gen_location_types() -> pd.DataFrame:
    return pd.DataFrame({
        "location_type_id": np.arange(1, len(LOCATION_TYPES) + 1),
        "code": [c for c, _ in LOCATION_TYPES],
        "name": [n for _, n in LOCATION_TYPES],
    })


def gen_centers(n: int, rng) -> pd.DataFrame:
    is_partner = rng.random(n) < 0.3
    return pd.DataFrame({
        "center_id": np.arange(1, n + 1),
        "name": [f"Центр-{i}" for i in range(1, n + 1)],
        "is_partner": is_partner,
        "parent_id": rng.choice([0, 1], n),
        "fixed_trip_cost": rng.uniform(4000, 9000, n).round(0),
        "fixed_trip_cost_weekend": rng.uniform(4800, 10500, n).round(0),
        "processing_fee_rate": rng.uniform(0.002, 0.008, n).round(4),
        "minimal_price": rng.uniform(1200, 2200, n).round(0),
        "work_schedule_id": rng.integers(1, 4, n),
        "operating_schedule": rng.choice(["06:00-22:00", "08:00-20:00", "00:00-24:00"], n),
        "funding_rate": rng.uniform(0.12, 0.17, n).round(4),
        "utc_offset": rng.choice([2, 3, 4, 5, 6, 7, 8, 9, 11, 12], n),
        "supports_urgent_orders": rng.random(n) < 0.6,
        "urgent_order_limit": rng.integers(30, 90, n),
        "planned_order_limit": rng.integers(120, 260, n),
        "auto_approval": rng.random(n) < 0.5,
        "daily_capacity": rng.integers(8, 22, n),
        "partner_cost": np.where(is_partner, rng.uniform(800, 1500, n).round(0), 0.0),
    })


def gen_locations(n: int, loc_types, rng) -> pd.DataFrame:
    lt_ids = loc_types["location_type_id"].values
    return pd.DataFrame({
        "location_id": np.arange(1, n + 1),
        "name": [f"Локация-{i}" for i in range(1, n + 1)],
        "location_type_id": rng.choice(lt_ids, n, p=np.array([0.26, 0.12, 0.10, 0.04, 0.12, 0.10, 0.13, 0.13])),
        "oktmo": rng.choice([45000000, 40000000, 66000000, 63000000, 78000000, 57000000, 61000000, 69000000], n),
        "fias_id": [f"fias-{i:06d}" for i in range(1, n + 1)],
    })


def gen_atm_models() -> pd.DataFrame:
    return pd.DataFrame({
        "model_id": np.arange(1, 7),
        "name": [f"Model-{c}" for c in "ABCDEF"],
        # наличие рециклинга (приём + повторная выдача наличных) как свойство модели
        "has_recycling": [False, False, True, False, True, True],
    })


def gen_cassette_specs(currencies, denominations) -> pd.DataFrame:
    rows, sid = [], 0
    for cur in currencies:
        for d in denominations:
            sid += 1
            rows.append({"spec_id": sid, "cassette_type": "recycle",
                         "currency_code": cur, "denomination": d, "capacity": 600})
    sid += 1
    rows.append({"spec_id": sid, "cassette_type": "deposit",
                 "currency_code": currencies[0], "denomination": None, "capacity": 3000})
    sid += 1
    rows.append({"spec_id": sid, "cassette_type": "reject",
                 "currency_code": None, "denomination": None, "capacity": 500})
    return pd.DataFrame(rows)


def gen_currency() -> pd.DataFrame:
    return pd.DataFrame({
        "currency_code": ["RUB", "USD", "EUR"],
        "name": ["Российский рубль", "Доллар США", "Евро"],
        "iso_numeric": [643, 840, 978],
    })


def gen_work_schedule() -> pd.DataFrame:
    return pd.DataFrame({
        "work_schedule_id": [1, 2, 3],
        "name": ["5/2 будни", "6/1", "7/0 круглосуточно"],
        "work_days": [5, 6, 7],
    })


def gen_encashment_templates() -> pd.DataFrame:
    return pd.DataFrame({
        "template_id": [1, 2, 3],
        "name": ["Стандарт", "Высокий оборот", "Низкий оборот"],
    })


def gen_model_cassette_spec(atms_df, cassette_specs, rng) -> pd.DataFrame:
    """Состав кассет по моделям: каждая модель имеет свой набор recycle-кассет."""
    rec = cassette_specs[cassette_specs.cassette_type == "recycle"]
    rows = []
    for model_id in atms_df["model_id"].unique():
        # от 2 до всех номиналов
        k = int(rng.integers(2, len(rec) + 1))
        pick = rec.sample(k, random_state=int(model_id)).sort_values("denomination")
        slot = 1
        for _, s in pick.iterrows():
            rows.append({"model_id": model_id, "slot_no": slot,
                         "cassette_type": "recycle", "currency_code": s["currency_code"],
                         "denomination": s["denomination"], "capacity": s["capacity"]})
            slot += 1
        # депозитная + реджект-кассеты
        rows.append({"model_id": model_id, "slot_no": slot, "cassette_type": "deposit",
                     "currency_code": "RUB", "denomination": None, "capacity": 3000})
        rows.append({"model_id": model_id, "slot_no": slot + 1, "cassette_type": "reject",
                     "currency_code": None, "denomination": None, "capacity": 500})
    return pd.DataFrame(rows)


def gen_atms(n, centers, locations, models, rng) -> pd.DataFrame:
    cids = centers["center_id"].values
    lt_by_loc = locations.set_index("location_id")["location_type_id"]
    rec_by_model = models.set_index("model_id")["has_recycling"]
    df = pd.DataFrame({
        "atm_id": np.arange(1, n + 1),
        "model_id": rng.choice(models["model_id"].values, n),
        "location_id": rng.choice(locations["location_id"].values, n, replace=False),
        "center_id": rng.choice(cids, n),
        "security_level": rng.integers(1, 5, n),
        "load_rule": rng.choice(["dynamic", "template"], n, p=[0.8, 0.2]),
        "operating_schedule": rng.choice(["24/7", "09:00-21:00", "10:00-20:00"], n, p=[0.5, 0.3, 0.2]),
        "inside_bank": rng.random(n) < 0.2,
        "public_access": rng.random(n) < 0.9,
        "encashment_template_id": rng.integers(1, 4, n),
        "is_auto_encashment_enabled": rng.random(n) < 0.6,
        "status": "Enabled",
        "state": "working",
    })
    # гео-координаты в 10 городах РФ (смещены — синтетика)
    rng_cities = rng.choice([59.9, 55.0, 56.8, 54.7, 53.2, 51.5, 48.7, 43.6, 55.8, 58.0], n)
    df["latitude"] = (rng_cities + rng.normal(0, 0.05, n)).round(5)
    df["longitude"] = (rng.choice([30.3, 82.9, 60.6, 55.9, 50.1, 46.0, 44.5, 39.9, 49.1, 56.3], n)
                       + rng.normal(0, 0.05, n)).round(5)
    df["location_type_id"] = df["location_id"].map(lt_by_loc)
    df["has_recycling"] = df["model_id"].map(rec_by_model)
    return df


# --------------------------------------------------------------------------- #
# Спрос (векторизовано)
# --------------------------------------------------------------------------- #
def gen_requested_demand(atms, dates, cal, cfg, rng, macro, loc_types, locations) -> pd.DataFrame:
    """Запрошенный Cash-Out/Cash-In по ATM × день (логнормальный хвост)."""
    n_atm = len(atms)
    nd = len(dates)

    # базовый уровень по ATM: вариация CV ~ 0.4-0.5 между ATM,
    # масштабируется под ёмкость устройства (как в реальной эксплуатации)
    base = atms["capacity_rub"].values / 80.0 * rng.lognormal(0, 0.3, size=n_atm)
    base = base * np.where(atms["has_recycling"], 0.85, 1.0)

    # профиль дня недели по типу локации
    dow_profiles = {
        "residential": [0.95, 0.97, 1.00, 1.03, 1.18, 1.05, 0.90],
        "business":    [0.90, 1.05, 1.10, 1.12, 1.15, 0.82, 0.70],
        "mall":        [0.80, 0.85, 0.90, 0.95, 1.10, 1.30, 1.25],
        "resort":      [0.80, 0.85, 0.90, 0.95, 1.00, 1.25, 1.30],
        "branch":      [1.00, 1.05, 1.05, 1.05, 1.05, 0.85, 0.75],
        "transport":   [0.98, 1.02, 1.02, 1.02, 1.10, 1.00, 0.85],
        "university":  [0.85, 1.05, 1.10, 1.10, 1.15, 0.70, 0.60],
        "industrial":  [0.95, 1.02, 1.02, 1.02, 1.08, 0.98, 0.92],
    }
    # эффект праздника по локации (снижение, кроме транспорта)
    holiday_effect = {"residential": 0.85, "business": 0.75, "mall": 0.90, "resort": 1.05,
                      "branch": 0.80, "transport": 1.10, "university": 0.70, "industrial": 0.90}

    # --- профили Cash-In (свой недельный ритм, смещённый от Cash-Out) ---
    dow_in = {
        "residential": [0.95, 1.00, 1.00, 1.00, 1.10, 0.98, 0.90],
        "business":    [0.85, 1.12, 1.15, 1.15, 1.10, 0.70, 0.55],
        "mall":        [0.85, 0.90, 0.92, 0.95, 1.08, 1.25, 1.20],
        "resort":      [0.85, 0.90, 0.90, 0.92, 1.00, 1.20, 1.25],
        "branch":      [0.95, 1.10, 1.10, 1.10, 1.08, 0.80, 0.70],
        "transport":   [0.98, 1.02, 1.02, 1.02, 1.10, 1.02, 0.90],
        "university":  [0.90, 1.05, 1.08, 1.08, 1.10, 0.75, 0.65],
        "industrial":  [0.95, 1.05, 1.05, 1.05, 1.08, 0.95, 0.90],
    }
    # праздничный эффект для Cash-In (чуть другой, чтобы ряды расходились)
    holiday_in = {"residential": 0.90, "business": 0.70, "mall": 0.85, "resort": 1.00,
                  "branch": 0.75, "transport": 1.00, "university": 0.80, "industrial": 0.90}

    lt_code = atms["location_id"].map(
        locations.set_index("location_id")["location_type_id"]
    ).map(loc_types.set_index("location_type_id")["code"]).values

    dow_arr = cal["day_of_week"].values
    hol_arr = cal["is_holiday"].values
    doy_arr = cal["doy"].values
    month_arr = cal["month"].values
    year_arr = cal["year"].values

    dowf = np.array([dow_profiles[c] for c in lt_code])            # n_atm x 7
    doweff = dowf[:, dow_arr]                                       # n_atm x nd
    holeff = np.array([holiday_effect.get(c, 1.0) for c in lt_code])[:, None]
    holeff = np.where(hol_arr[None, :] == 1, holeff, 1.0)

    yearly = 1 + 0.4 * np.sin(2 * np.pi * (doy_arr - 190) / 365)
    monthly = 1 + 0.18 * np.isin(month_arr, [7, 8, 12])
    # тренд + влияние макро (ключевая ставка -> умеренное)
    t = np.arange(nd)
    trend = 1 + 0.0002 * t
    macro_eff = 1 + 0.25 * (macro["key_rate"].values / macro["key_rate"].mean() - 1)
    # отдельные тренд/макро/месячные эффекты для Cash-In (чтобы тренды не дублировались)
    trend_in = 1 + 0.0001 * t                                    # Cash-In растёт медленнее
    macro_eff_in = 1 + 0.40 * (macro["key_rate"].values / macro["key_rate"].mean() - 1)
    monthly_in = 1 + 0.25 * np.isin(month_arr, [3, 4, 9, 10])    # Cash-In пик в межсезонье

    # --- годовые эффекты: уровень, амплитуда и фаза сезонности меняются по годам ---
    # чтобы годы НЕ повторяли друг друга идеально (реалистичная межгодовая вариация)
    _ys = np.unique(year_arr)
    _lvl = {int(y): 1 + rng.normal(0, 0.12) for y in _ys}   # сдвиг уровня года (±12%)
    _amp = {int(y): 1 + rng.normal(0, 0.35) for y in _ys}   # вариация амплитуды сезона
    _pha = {int(y): rng.normal(0, 25) for y in _ys}         # сдвиг фазы сезона (дни)
    yearly = np.array([
        _lvl[int(y)] * (1 + 0.4 * _amp[int(y)] * np.sin(2 * np.pi * (doy_arr[i] - 190 + _pha[int(y)]) / 365))
        for i, y in enumerate(year_arr)])
    # СВОЯ годовая вариация для Cash-In (независимые случайные эффекты)
    _lvl_i = {int(y): 1 + rng.normal(0, 0.12) for y in _ys}
    _amp_i = {int(y): 1 + rng.normal(0, 0.40) for y in _ys}
    _pha_i = {int(y): rng.normal(0, 30) for y in _ys}
    yearly_in = np.array([
        _lvl_i[int(y)] * (1 + 0.4 * _amp_i[int(y)] * np.sin(2 * np.pi * (doy_arr[i] - 190 + _pha_i[int(y)]) / 365))
        for i, y in enumerate(year_arr)])

    noise = np.exp(rng.normal(0, cfg["heavy_tail"], size=(n_atm, nd)))
    cv_per_atm = 1 + cfg["noise"] * rng.random(n_atm)[:, None]

    cash_out = base[:, None] * doweff * holeff * yearly[None, :] * monthly[None, :] \
        * trend[None, :] * macro_eff[None, :] * noise * cv_per_atm

    # зарплатный день (1-е и 15-е) -> всплеск выдачи (сильнее в жилых районах)
    payday = np.isin(cal["day_of_month"].values, [1, 15])
    payday_eff = 1 + 0.12 * (1 + 0.5 * (lt_code == "residential")[:, None]) * payday[None, :]
    cash_out = cash_out * payday_eff

    # --- Cash-In: коррелирует с Cash-Out (общие макро/сезон), но не пропорционален ---
    dowf_in = np.array([dow_in[c] for c in lt_code])
    doweff_in = dowf_in[:, dow_arr]
    hol_in = np.array([holiday_in.get(c, 1.0) for c in lt_code])[:, None]
    hol_in_eff = np.where(hol_arr[None, :] == 1, hol_in, 1.0)

    # уровень вноса относительно выдачи: у рециклинговых выше, у каждого ATM свой
    in_level = np.where(atms["has_recycling"],
                        rng.uniform(0.7, 1.4, n_atm),
                        rng.uniform(0.25, 0.7, n_atm))[:, None]

    # медленный годовой дрейф соотношения in/out
    ratio_drift = 1 + 0.15 * np.sin(2 * np.pi * (doy_arr - 50) / 365)
    # конец месяца -> рост вноса (торговая выручка), сильнее у бизнеса
    eom = (cal["day_of_month"].values >= 27)
    eom_eff = 1 + 0.25 * eom * (1 + 0.5 * (lt_code == "business")[:, None])

    # независимый шум для вноса
    noise_in = np.exp(rng.normal(0, cfg["heavy_tail"], size=(n_atm, nd)))
    cv_in = 1 + cfg["noise"] * rng.random(n_atm)[:, None]

    cash_in = base[:, None] * in_level
    for _f in [doweff_in, hol_in_eff, yearly_in[None, :], monthly_in[None, :],
               trend_in[None, :], macro_eff_in[None, :], ratio_drift[None, :],
               eom_eff, noise_in, cv_in]:
        cash_in = cash_in * _f

    # округляем до кратного 100, чтобы executed_* раскладывался на операции
    # по номиналам (100..5000) без остатка и суммы сходились точно
    atm_ids = atms["atm_id"].values
    out_rows = []
    for i in range(n_atm):
        out_rows.append(pd.DataFrame({
            "atm_id": atm_ids[i], "date": dates,
            "requested_cash_out": np.maximum(cash_out[i], 0).round(-2),
            "requested_cash_in": np.maximum(cash_in[i], 0).round(-2),
            "location_id": atms["location_id"].values[i],
        }))
    return pd.concat(out_rows, ignore_index=True)


# --------------------------------------------------------------------------- #
# Инциденты / простои
# --------------------------------------------------------------------------- #
def gen_incidents(atms, dates, cfg, rng) -> pd.DataFrame:
    nd = len(dates)
    rows = []
    # часть ATM получает простои разной длительности
    for _, a in atms.iterrows():
        n_inc = int(rng.poisson(0.8))
        for _ in range(n_inc):
            start = int(rng.integers(0, nd))
            dur = int(rng.integers(1, 5))
            end = min(start + dur, nd - 1)
            reason = rng.choice(["outage", "maintenance", "error", "overflow"], p=[0.5, 0.25, 0.15, 0.1])
            rows.append({
                "incident_id": len(rows) + 1, "atm_id": a["atm_id"],
                "issue_id": int(rng.integers(1000, 9999)),
                "start_dttm": dates[start], "end_dttm": dates[end],
                "reason": reason, "is_outage": int(reason != "maintenance"),
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Балансы: исполненный спрос, остатки, загрузки
# --------------------------------------------------------------------------- #
def build_availability(atms, incidents, dates):
    """Доступность ATM по дням из инцидентов: dict atm_id -> np.ndarray(bool)."""
    nd = len(dates)
    date_idx = pd.Series(np.arange(nd), index=dates)
    avail_map = {}
    for _, atm in atms.iterrows():
        aid = int(atm["atm_id"])
        avail = np.ones(nd, dtype=bool)
        for _, inc in incidents[incidents.atm_id == aid].iterrows():
            s = date_idx[inc.start_dttm]; e = date_idx[inc.end_dttm]
            if inc.is_outage == 1:
                avail[s:e + 1] = False
        avail_map[aid] = avail
    return avail_map


def aggregate_operations(operations):
    """Агрегирует atm_operation до ATM × день.

    requested = Σ amount (все попытки); executed = Σ amount (status=success);
    unserved = Σ amount (failed + cancelled) = requested - executed.
    """
    op = operations.copy()
    op["side"] = op["operation"].map({"cash_out": "out", "cash_in": "in"})
    op["executed"] = (op["status"] == "success")

    pt_all = op.pivot_table(index=["atm_id", "operation_at"], columns="side",
                            values="amount", aggfunc="sum", fill_value=0.0).reset_index()
    pt_done = op[op.executed].pivot_table(index=["atm_id", "operation_at"], columns="side",
                                          values="amount", aggfunc="sum", fill_value=0.0).reset_index()

    out = pt_all.rename(columns={"operation_at": "date", "out": "requested_cash_out",
                                 "in": "requested_cash_in"})
    done = pt_done.rename(columns={"operation_at": "date", "out": "executed_cash_out",
                                   "in": "executed_cash_in"})
    m = out.merge(done, on=["atm_id", "date"], how="left")
    m["executed_cash_out"] = m["executed_cash_out"].fillna(0.0)
    m["executed_cash_in"] = m["executed_cash_in"].fillna(0.0)
    m["unserved_cash_out"] = m["requested_cash_out"] - m["executed_cash_out"]
    m["unserved_cash_in"] = m["requested_cash_in"] - m["executed_cash_in"]
    return m


def simulate(atms, agg, dates, loc_hist, cassette_specs, model_specs, cfg, rng, avail_map):
    """Последовательная симуляция остатков по ATM.

    Принимает агрегат операций (requested/executed/unserved) и готовую
    доступность. Возвращает dailies (atm × date): executed_out/in, unserved,
    balance, actual_load/unload, load_event, is_available; а также load_events и
    snapshots.
    """
    dailies = []
    loads = []
    unloads = []
    snap_rows = []
    counter_rows = []
    orders = []
    order_snap = []

    by_atm = {atm: g.sort_values("date") for atm, g in agg.groupby("atm_id")}
    nd = len(dates)
    date_idx = pd.Series(np.arange(nd), index=dates)

    # реестр кассет по ATM: набор recycle-слотов из модели
    # model_id -> list of (slot, denomination, capacity)
    model_cass = {}
    for model_id, g in model_specs.groupby("model_id"):
        model_cass[model_id] = [
            (int(r["slot_no"]), int(r["denomination"]) if pd.notna(r["denomination"]) else None,
             int(r["capacity"]), r["cassette_type"])
            for _, r in g.iterrows()
        ]

    order_seq = 0
    for _, atm in atms.iterrows():
        aid = int(atm["atm_id"])
        d = by_atm[aid]
        start = int(atm["start_idx"]) if "start_idx" in atms.columns else 0
        req_out = d["requested_cash_out"].values
        req_in = d["requested_cash_in"].values
        exec_out = d["executed_cash_out"].values
        exec_in = d["executed_cash_in"].values
        unserved_out = d["unserved_cash_out"].values
        unserved_in = d["unserved_cash_in"].values
        dates_this = d["date"].values

        # доступность по инцидентам (из build_availability)
        avail = avail_map[aid]

        # временно-корректная локация из истории перемещений (дата → location_id)
        loc_arr = np.empty(nd, dtype=int)
        h = loc_hist[loc_hist.atm_id == aid].sort_values("valid_from")
        for _, r in h.iterrows():
            s = date_idx[r.valid_from]; e = date_idx[r.valid_to]
            loc_arr[s:e + 1] = int(r["location_id"])

        # ёмкость ATM в рублях (по recycle-кассетам: число банкнот × номинал)
        cass = model_cass.get(int(atm["model_id"]), [])
        recycle = [c for c in cass if c[3] == "recycle"]
        capacity = sum(c[2] * c[1] for c in recycle)  # ₽
        min_balance = int(capacity * rng.uniform(0.03, 0.08))
        first_rec_cid = aid * 100 + min(c[0] for c in recycle) if recycle else aid * 100 + 1

        balance = float(capacity * rng.uniform(0.45, 0.6))
        load_interval = int(rng.integers(10, 18))
        counter = 0
        cur_order = None
        last_balance = balance

        # `d` уже обрезан по start_idx (для «новых» ATM): позиция k здесь соответствует
        # ОРИГИНАЛЬНОМУ дню (start + k). avail/loc_arr — полной длины (по всем дням),
        # поэтому индексируем их со смещением start.
        for k in range(len(dates_this)):
            day = dates_this[k]
            avail_orig = start + k
            is_load_day = (counter >= load_interval) and avail[avail_orig]
            actual_load = 0.0
            actual_unload = 0.0

            if is_load_day:
                # выгрузка избытка, затем загрузка до 80%
                over = max(balance - capacity * 0.5, 0)
                actual_unload = over
                target = capacity * 0.8
                actual_load = max(target - (balance - over), 0)
                counter = 0

                # наряд
                order_seq += 1
                otype = rng.choice(["Loading", "LoadingUnloading"], p=[0.55, 0.45])
                orders.append({
                    "order_id": order_seq, "date_created": day,
                    "date_end": day, "atm_id": aid, "order_type": otype,
                    "order_status": "Completed", "joint": 0, "route_id": None, "stop_no": None,
                })
                cur_order = order_seq

            balance = balance + exec_in[k] - exec_out[k] - actual_unload + actual_load
            balance = max(min(balance, float(capacity)), 0.0)

            dailies.append({
                "atm_id": aid, "currency_code": "RUB", "date": day,
                "requested_cash_out": req_out[k], "executed_cash_out": exec_out[k],
                "requested_cash_in": req_in[k], "executed_cash_in": exec_in[k],
                "unserved_cash_out": unserved_out[k], "unserved_cash_in": unserved_in[k],
                "actual_load": round(float(actual_load), 2), "actual_unload": round(float(actual_unload), 2),
                "balance": round(float(balance), 2), "is_available": int(avail[avail_orig]), "is_outage": int(not avail[avail_orig]),
                "load_event": int(is_load_day), "location_id": int(loc_arr[avail_orig]),
            })

            # загрузка по номиналам recycle-кассет (детализация)
            if is_load_day and actual_load > 0 and recycle:
                denoms = [c[1] for c in recycle]
                caps = np.array([c[2] for c in recycle], dtype=float)
                w = caps / caps.sum()
                share = actual_load * w
                for (slot, denom, cap, _), amt in zip(recycle, share):
                    cnt = int(round(amt / denom))
                    if cnt > 0:
                        loads.append({
                            "load_detail_id": len(loads) + 1, "order_id": cur_order,
                            "atm_id": aid, "processed_at": day, "cassette_type": "recycle",
                            "denomination": denom, "currency_code": "RUB",
                            "cnt": cnt, "sum": cnt * denom,
                        })
                if actual_unload > 0:
                    caps_u = np.array([c[2] for c in recycle], dtype=float)
                    for (slot, denom, cap, _), amt in zip(recycle, actual_unload * (caps_u / caps_u.sum())):
                        cnt = int(round(amt / denom))
                        if cnt > 0:
                            unloads.append({
                                "unload_detail_id": len(unloads) + 1, "order_id": cur_order,
                                "atm_id": aid, "processed_at": day, "cassette_type": "recycle",
                                "denomination": denom, "currency_code": "RUB",
                                "cnt": cnt, "sum": float(cnt * denom), "remaining_cnt": 0,
                            })

            # снимки кассет в день загрузки
            if is_load_day:
                snap_id = len(snap_rows) + 1
                snap_rows.append({
                    "snapshot_id": snap_id, "atm_id": aid,
                    "cassette_id": first_rec_cid, "capacity": capacity,
                    "type": "recycle", "processed_at": day, "location_id": int(loc_arr[avail_orig]),
                })
                order_snap.append({"order_id": cur_order, "snapshot_id": snap_id, "processed_at": day})
                # счётчик: распределяем баланс по номиналам (примерно)
                if recycle and balance > 0:
                    denoms = np.array([c[1] for c in recycle], dtype=float)
                    w = np.array([c[2] for c in recycle], dtype=float)
                    bal_per = balance * (w / w.sum())
                    for (slot, denom, cap, _), amt in zip(recycle, bal_per):
                        cnt = int(round(amt / denom))
                        counter_rows.append({
                            "counter_id": len(counter_rows) + 1, "snapshot_id": snap_id,
                            "denomination": denom, "currency_code": "RUB",
                            "cnt": max(cnt, 0), "cassette_role": "recycle",
                        })

            counter += 1
            last_balance = balance

    dailies_df = pd.DataFrame(dailies)
    return (dailies_df, pd.DataFrame(loads), pd.DataFrame(unloads),
            pd.DataFrame(snap_rows), pd.DataFrame(counter_rows),
            pd.DataFrame(orders), pd.DataFrame(order_snap))


# --------------------------------------------------------------------------- #
# Операции (пооперационно, с номиналами и статусом)
# --------------------------------------------------------------------------- #
def _split_amount(amount, rng):
    """Разбивает сумму (кратную 100) на случайные порции-попытки (кратные 100).

    Сумма порций ТОЧНО равна amount. Средний размер порции ~ 11 000 ₽.
    """
    amount = int(round(float(amount)))
    n = max(1, int(rng.poisson(max(amount, 100) / 11000)))
    parts = rng.dirichlet(np.ones(n)) * amount
    rounded = np.maximum((parts / 100).round(), 1).astype(int) * 100
    # подгоняем последнюю часть, чтобы сумма сошлась точно (diff кратен 100)
    rounded[-1] += amount - rounded.sum()
    return rounded[rounded > 0].astype(int)


def _pick_denomination(amount, denominations, rng):
    """Номинал из denominations, на который делится amount (минимум 100)."""
    cand = [int(d) for d in denominations if amount % int(d) == 0]
    if not cand:
        cand = [100]
    return int(rng.choice(cand))


def gen_operations(demand, avail_map, denominations, rng, p_fail=0.008, p_cancel=0.012, start_map=None):
    """Генерирует операции-попытки из запрошенного спроса (ATM × день).

    requested_* раскладывается на отдельные попытки (Σ попыток == requested).
    Каждая попытка получает статус:
      - success   — выполнено; amount = count * denomination;
      - failed    — не выполнено из-за ATM (простой/сбой); denomination = None;
      - cancelled — клиент отменил; denomination = None.
    В дни простоя (avail=False) все попытки failed.
    Инварианты: Σ amount == requested; Σ amount(success) == executed;
    Σ amount(failed + cancelled) == unserved.

    start_map: {atm_id: day_index} — для «новых» ATM (cold start) дни до старта не генерируются,
    чтобы atm_operation и atm_daily остались согласованными (без операций «до запуска»).
    """
    start_map = start_map or {}
    rows = []
    oid = 0
    for aid, g in demand.groupby("atm_id"):
        g = g.sort_values("date")
        avail = avail_map[int(aid)]
        s0 = int(start_map.get(int(aid), 0))
        for j, (_, r) in enumerate(g.iterrows()):
            if j < s0:
                continue
            avail_day = bool(avail[j])
            for side, col in [("cash_out", "requested_cash_out"),
                              ("cash_in", "requested_cash_in")]:
                amt = float(r[col])
                if amt <= 0:
                    continue
                for p in _split_amount(amt, rng):
                    if not avail_day:
                        status = "failed"
                    else:
                        u = rng.random()
                        if u < p_fail:
                            status = "failed"
                        elif u < p_fail + p_cancel:
                            status = "cancelled"
                        else:
                            status = "success"
                    denom = _pick_denomination(p, denominations, rng) if status == "success" else None
                    oid += 1
                    rows.append((oid, aid, r["date"], side, "RUB", float(p), denom, status))
    return pd.DataFrame(rows, columns=[
        "operation_id", "atm_id", "operation_at", "operation", "currency_code",
        "amount", "denomination", "status"])


# --------------------------------------------------------------------------- #
# Маршруты инкассации
# --------------------------------------------------------------------------- #
def gen_routes(orders, atms, centers, dates, rng) -> pd.DataFrame:
    # наряды с загрузкой группируются в маршруты по центру/дате
    ord_df = orders.copy()
    ord_df["date"] = pd.to_datetime(ord_df["date_created"])
    ord_df["center_id"] = ord_df["atm_id"].map(atms.set_index("atm_id")["center_id"])
    routes = []
    stops = []
    rid = 0
    trip = ord_df[ord_df["order_type"] != "Technical"].groupby(["center_id", "date"])
    for (center_id, date), g in trip:
        rid += 1
        routes.append({"route_id": rid, "center_id": center_id, "route_date": date,
                       "route_duration_min": int(len(g) * rng.integers(8, 15) + rng.integers(30, 90))})
        stop = 1
        for _, o in g.iterrows():
            stops.append({"route_id": rid, "stop_no": stop, "atm_id": o["atm_id"],
                          "service_time_min": int(rng.integers(8, 18))})
            stop += 1
    return pd.DataFrame(routes), pd.DataFrame(stops)


# --------------------------------------------------------------------------- #
# Физические кассеты (по модели ATM) + установки по слотам
# --------------------------------------------------------------------------- #
def build_cassettes(atms, model_specs, cassette_specs, dates) -> (pd.DataFrame, pd.DataFrame):
    """Создаёт физические кассеты для каждого ATM по его модели.

    На каждую модель (`model_cassette_spec`) заводится по одной физической кассете
    на слот; кассете присваивается spec_id из справочника cassette_spec
    (по типу/валюте/номиналу). Возвращает (cassette, cassette_installation).
    """
    spec_lookup = {}
    for _, s in cassette_specs.iterrows():
        spec_lookup[(s["cassette_type"], s["currency_code"], s["denomination"])] = int(s["spec_id"])

    cass_rows, inst_rows = [], []
    for _, atm in atms.iterrows():
        aid = int(atm["atm_id"])
        ms = model_specs[model_specs["model_id"] == atm["model_id"]].sort_values("slot_no")
        for _, s in ms.iterrows():
            key = (s["cassette_type"], s["currency_code"], s["denomination"])
            spec_id = spec_lookup.get(key)
            if spec_id is None:
                continue
            cid = aid * 100 + int(s["slot_no"])
            cass_rows.append({"cassette_id": cid, "spec_id": spec_id})
            inst_rows.append({"cassette_id": cid, "atm_id": aid,
                              "slot_no": int(s["slot_no"]), "installed_at": dates[0], "removed_at": None})
    return pd.DataFrame(cass_rows), pd.DataFrame(inst_rows)


# --------------------------------------------------------------------------- #
# Главная
# --------------------------------------------------------------------------- #
def main():
    cfg = load_cfg()
    syn = cfg["synthetic"]
    rng = np.random.default_rng(cfg["project"]["seed"])

    out_tables = ROOT / cfg["project"]["data_dir"] / "tables"
    out_tables.mkdir(parents=True, exist_ok=True)

    dates = pd.date_range(syn["start_date"], syn.get("end_date", None), freq="D")
    if len(dates) == 0 or (syn.get("end_date") and dates[-1] > pd.to_datetime(syn["end_date"])):
        dates = pd.date_range(syn["start_date"], periods=syn["n_days"], freq="D")
    holidays = ["2024-01-01", "2024-03-08", "2024-05-01", "2024-06-12", "2024-11-04",
                "2025-01-01", "2025-03-08", "2025-05-01", "2025-06-12", "2025-11-04",
                "2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07", "2025-05-09",
                "2026-01-01", "2026-02-23", "2026-03-08", "2026-05-01", "2026-05-09",
                "2026-06-12", "2026-11-04"]

    cal = gen_calendar_day(dates, holidays)
    macro = gen_macro_daily(dates, rng)
    noncash = gen_noncash_daily(dates, rng)
    loc_types = gen_location_types()
    centers = gen_centers(syn["n_centers"], rng)
    locations = gen_locations(syn["n_locations"], loc_types, rng)
    models = gen_atm_models()
    specs = gen_cassette_specs(syn["currencies"], syn["denominations"])
    cur = gen_currency()
    ws = gen_work_schedule()
    templates = gen_encashment_templates()

    atms = gen_atms(syn["n_atms"], centers, locations, models, rng)
    model_specs = gen_model_cassette_spec(atms, specs, rng)

    # ёмкость ATM в рублях (для спроса и балансов)
    model_cap = {}
    for mid, g in model_specs[model_specs.cassette_type == "recycle"].groupby("model_id"):
        model_cap[mid] = int(sum(r["denomination"] * r["capacity"] for _, r in g.iterrows()))
    atms["capacity_rub"] = atms["model_id"].map(model_cap)

    # ХОЛОДНЫЙ СТАРТ: часть ATM — «новые», появляются позже начала периода (короткая история),
    # НО обязательно В ПРЕДЕЛАХ train-периода, чтобы у каждого нового ATM была и train-история,
    # и val/test-покрытие (иначе «новый» ATM был бы невидим моделью в test и метрика смешивала бы
    # cold/warm start без стратификации). max_start = последний день train (до VAL_START).
    n_days = len(dates)
    min_hist = int(syn.get("seed_min", 42))
    val_start_day = int(np.searchsorted(dates, np.datetime64("2025-09-01")))  # 609 (VAL_START)
    max_start = val_start_day - 1                                             # 608 — последний день train
    new_frac = float(syn.get("new_atm_fraction", 0.0))
    rng_new = np.random.default_rng(2026)
    is_new = rng_new.random(len(atms)) < new_frac
    start_idx = np.zeros(len(atms), dtype=int)
    for i, a in enumerate(atms["atm_id"]):
        if is_new[i]:
            # старт в [45% периода, последний день train] → короткая история, но с train+val+test
            start_idx[i] = int(rng_new.integers(int(n_days * 0.45), max_start + 1))
    atms["start_idx"] = start_idx
    atms["history_days_total"] = n_days - start_idx

    # перемещения части ATM
    move_ids = atms.sample(frac=syn["move_fraction"], random_state=1)["atm_id"].tolist()
    move_day = dates[int(syn["n_days"] * 0.5)]
    loc_hist = []
    for _, a in atms.iterrows():
        loc_hist.append({"atm_id": a["atm_id"], "location_id": a["location_id"],
                         "valid_from": dates[0], "valid_to": move_day - pd.Timedelta(days=1)
                         if a["atm_id"] in move_ids else dates[-1]})
    for aid in move_ids:
        new_loc = int(rng.choice(locations["location_id"].values))
        atms.loc[atms.atm_id == aid, "location_id"] = new_loc
        atms.loc[atms.atm_id == aid, "location_type_id"] = locations.set_index("location_id").loc[new_loc, "location_type_id"]
        loc_hist.append({"atm_id": aid, "location_id": new_loc, "valid_from": move_day, "valid_to": dates[-1]})
    loc_hist = pd.DataFrame(loc_hist)

    # спрос
    demand = gen_requested_demand(atms, dates, cal, syn, rng, macro, loc_types, locations)

    # инциденты
    incidents = gen_incidents(atms, dates, syn, rng)

    # операции (источник дневных агрегатов) + доступность
    avail_map = build_availability(atms, incidents, dates)
    start_map = dict(zip(atms["atm_id"].astype(int), atms["start_idx"].astype(int)))
    operations = gen_operations(demand, avail_map, syn["denominations"], rng, start_map=start_map)
    daily_agg = aggregate_operations(operations)

    # симуляция остатков/загрузок на основе агрегата операций
    (dailies, loads, unloads, snapshots, counters, orders, order_snap) = \
        simulate(atms, daily_agg, dates, loc_hist, specs, model_specs, syn, rng, avail_map)

    # маршруты инкассации + бэкфилл route_id/stop_no в наряды
    routes, stops = gen_routes(orders, atms, centers, dates, rng)
    rs_map = stops.merge(routes[["route_id", "route_date"]], on="route_id", how="left").drop_duplicates(["atm_id", "route_date"])
    rs_map = rs_map.set_index(["atm_id", "route_date"])
    for i, r in orders.iterrows():
        if r["order_type"] != "Technical":
            key = (r["atm_id"], pd.to_datetime(r["date_created"]))
            if key in rs_map.index:
                orders.at[i, "route_id"] = int(rs_map.loc[key, "route_id"])
                orders.at[i, "stop_no"] = int(rs_map.loc[key, "stop_no"])

    # кассеты (физические) по модели ATM + установки по слотам
    cassettes, cassette_installation = build_cassettes(atms, model_specs, specs, dates)

    # состояние/доступность устройств (из дневных данных)
    atm_status = pd.DataFrame({
        "atm_id": dailies["atm_id"], "processed_at": dailies["date"],
        "status": dailies["is_outage"].map(lambda x: "outage" if x else "working"),
        "is_available": dailies["is_available"],
    })

    tables = {
        "cash_center": centers, "location": locations, "location_type": loc_types,
        "atm_model": models, "model_cassette_spec": model_specs, "atm": atms,
        "atm_location_history": loc_hist, "currency": cur, "cassette_spec": specs,
        "cassette": cassettes, "cassette_installation": cassette_installation,
        "work_schedule": ws, "encashment_template": templates,
        "calendar_day": cal, "macro_daily": macro, "noncash_daily": noncash,
        "atm_daily": dailies, "atm_operation": operations,
        "atm_status": atm_status, "incident": incidents, "work_order": orders, "load_detail": loads,
        "unload_detail": unloads, "cassette_snapshot": snapshots,
        "cassette_counter": counters, "order_snapshot": order_snap,
        "collection_route": routes, "route_stop": stops,
    }

    for name, df in tables.items():
        df.to_csv(out_tables / f"{name}.csv", index=False)
        print(f"{name:24s} {len(df):>10,} rows")

    print("Единая обучающая витрина (ml_train_daily.csv) НЕ создаётся генератором — "
          "она формируется в EDA (eda/eda_result.ipynb, eda/eda.ipynb) из сырых реляционных таблиц.")


if __name__ == "__main__":
    main()