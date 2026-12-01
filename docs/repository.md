# Репозиторий: структура и назначение

Это полное описание того, что лежит в репозитории и зачем. README даёт только краткую
вводную; здесь — подробная карта файлов и связей между ними.

## Общая идея

Проект — конвейер от **данных** к **решению о загрузке инкассаций**: сгенерировать
синтетические данные, собрать обучающую витрину, обучить модели прогноза спроса
(Cash-Out / Cash-In), выбрать лучшую и на ретро-тесте сравнить наше решение о загрузке
с текущим правилом банка. Ниже всё разложено по папкам.

## Структура верхнего уровня

```
.
├── README.md            # краткая вводная (что это, что выбрали, как запустить)
├── config.yaml          # параметры генератора синтетических данных
├── generate.py          # генератор сырых реляционных таблиц (28 шт.)
├── requirements.txt     # зависимости
├── data/                # данные: сырые таблицы + единая обучающая витрина
├── eda/                 # исследовательский анализ + сборка витрины
├── training/            # обучение, выбор модели, ретро-тест
└── docs/                # описания (этот файл — одно из них)
```

## Корневые файлы

| Файл | Что это |
|---|---|
| `config.yaml` | Конфигурация генератора: 300 ATM, 20 КИЦ, 300 локаций, период 01.01.2024 — 01.11.2026, номиналы, доли простоев/перемещений/новых ATM, параметры правила загрузки (`load_rule`) |
| `generate.py` | Генератор сырых реляционных таблиц в `data/tables/` (воспроизводим, seed из конфига). Витрину НЕ строит |
| `requirements.txt` | Зависимости: генерация/EDA (pandas, numpy, matplotlib, scipy), обучение (scikit-learn, statsmodels, torch, lightgbm, catboost, prophet) |
| `.gitignore` | Исключения: сгенерированные данные `data/`, кеш, логи, локальные конфиги |

## `data/`

```
data/
├── ml_train_daily.csv        # ЕДИНАЯ обучающая витрина (ATM × день × валюта, 40 колонок)
└── tables/                   # 28 сырых реляционных таблиц
```

- **`ml_train_daily.csv`** — ключ + таргеты + все применимые признаки, без полей-утечек
  будущего. Единственный вход в `training/`. Создаётся в EDA (не генератором).
- **`tables/`** — сырые таблицы: справочники устройств (`atm`, `atm_model`,
  `model_cassette_spec`), локаций (`location`, `location_type`, `atm_location_history`),
  кассет и банкнот (`cassette*`, `cassette_spec`, `cassette_counter`), КИЦ/графиков
  (`cash_center`, `work_schedule`, `currency`, `encashment_template`), дневной спрос и
  доступность (`atm_daily`, `atm_operation`, `atm_status`, `incident`, `calendar_day`),
  инкассации и маршруты (`work_order`, `load_detail`, `unload_detail`, `order_snapshot`,
  `collection_route`, `route_stop`), внешние признаки (`macro_daily`, `noncash_daily`).

Подробности данных и витрины — в `docs/data_and_features.md`.

## `eda/`

```
eda/
└── eda_result.ipynb    # рабочий черновик аналитика: полный разбор + сборка ml_train_daily
```

Один ноутбук. Содержит обзор таблиц и полей, заполненность, тренды/сезонность, простои,
перемещения, доказательную базу отбора признаков и итоговое формирование единой обучающей
витрины `ml_train_daily.csv`.

## `training/`

```
training/
├── SCHEMA.md                 # карта связей между файлами training/ (кто кого вызывает)
├── split_data.py             # деление витрины на train/val/test (один раз)
├── evidence_base.py          # доказательная база отбора признаков -> selected_features.json
├── train_common.py           # ядро-библиотека: сплиты, метрики, реестр методов, признаки
├── run_models.py             # ЕДИНЫЙ файл обучения всех методов -> models/<out|in>/<метод>/
├── run_hybrid.py             # библиотека гибрида ARIMA + HGB
├── selected_features.json    # отобранные/исключённые признаки по таргетам
├── splits/                   # единые хронологические сплиты train/val/test
├── models/                   # результаты моделей по каждому потоку и методу
├── analysis_results_new.ipynb# выбор лучшей модели, метрики, графики, balance, холодный старт
├── retro_test.ipynb          # ретро-тест решений о загрузке (часть Б)
└── train_full.log            # лог запуска обучения
```

### Скрипты

| Скрипт | Роль |
|---|---|
| `split_data.py` | Делит витрину на train/val/test по времени (до 01.09.2025 / осень 2025 / 2026) → `splits/`. Запускается один раз |
| `evidence_base.py` | Считает η² (категориальные) и ранг Спирмена (непрерывные) против порога шума из перестановочного теста, **только на train** → `selected_features.json` |
| `train_common.py` | Ядро-библиотека: загрузка сплитов, метрики (WAPE/MAE/RMSE), реестр методов, набор признаков `FEATURES_SELECTED`. Его импортируют остальные скрипты |
| `run_models.py` | ЕДИНЫЙ файл обучения всех методов: naive_1, naive_7, ETS, SARIMA, Prophet, Linear, RandomForest, HistGradientBoosting, LightGBM, CatBoost, MLP, гибрид ARIMA+HGB. Перебираемые методы пишут каждую комбинацию в `hp_search.json`. Артефакт модели (`model.cbm` + `enc.joblib`) сохраняется только при переобучении через `--only --params` |
| `run_hybrid.py` | Библиотека гибрида ARIMA + HGB (используется `run_models.py`) |

### `models/`

```
models/
├── out/    # модели прогноза выдачи (Cash-Out)
└── in/     # модели прогноза приёма (Cash-In)
```

По каждому потоку и методу (которые есть в текущем прогоне):

- `catboost/` — выбранная модель: `model.cbm`, `enc.joblib`, `hp_search.json`,
  `results.json`, `predictions_1step.csv`, `predictions_recursive7.csv`;
- остальные сравниваемые методы — `hist_gradient_boosting/`, `lightgbm/`,
  `random_forest/`, `hybrid_arima_ml/`, `mlp_torch/`, `linear/` (перебор → `hp_search.json`),
  а также `naive_1/`, `naive_7/`, `ets/`, `sarima/`, `prophet/` (результаты + прогнозы).

В каждом `results.json` — метрики и использованные гиперпараметры; `hp_search.json` — перебор
(каждая комбинация с val/test WAPE); `predictions_1step.csv` — факт vs прогноз на 1 день;
`predictions_recursive7.csv` — рекурсивный 7-дневный прогноз.

### Ноутбуки

| Ноутбук | Что делает |
|---|---|
| `analysis_results_new.ipynb` | Выбор лучшей модели по `hp_search.json` (по минимальному WAPE на val), таблицы и графики, разворот остатка (balance), холодный старт (новые vs зрелые ATM) |
| `retro_test.ipynb` | Ретро-тест (часть Б): на фактических данных 2026 гоняет наше прогнозное решение о загрузке vs динамическое правило банка; считает заморозку, доступность, простои, число инкассаций |

Подход к обучению и выбор модели — в `docs/training_approach.md`; подход к ретро-тесту —
в `docs/retro_test_approach.md`.

## `docs/`

| Файл | Содержание |
|---|---|
| `repository.md` | **Этот файл** — полное описание репозитория |
| `data_and_features.md` | Данные и единая обучающая витрина |
| `training_approach.md` | Подход к обучению и выбор модели |
| `retro_test_approach.md` | Подход к построению ретро-теста |

## Как связаны части (конвейер)

```
generate.py ──► data/tables/ (28 сырых таблиц)
                     │
                     ▼  eda/eda_result.ipynb
              data/ml_train_daily.csv (витрина)
                     │
          ┌──────────┼──────────────┐
          ▼          ▼              ▼
  split_data.py  evidence_base.py  (train_common.py — ядро)
          │          │
          ▼          ▼
   splits/*.csv  selected_features.json
          │          │
          ▼          ▼
        run_models.py  (все методы, в т.ч. гибрид)
                     │
                     ▼
        models/<out|in>/<метод>/  (results.json, hp_search.json, прогнозы, артефакт)
                     │
                     ▼
        analysis_results_new.ipynb  (выбор модели, balance, холодный старт)
                     │
                     ▼
        retro_test.ipynb  (наше решение vs правило банка, часть Б)
```

Подробная карта связей внутри `training/` — в `training/SCHEMA.md`.