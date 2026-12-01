# Схема папки `training/` — как файлы связаны между собой

> Цель этого файла — дать карту, по которой понятно, **зачем нужен каждый файл**
> и **кто кого вызывает**. Это «карта связей», не описание кода.

---

## 1. Картинка одним взглядом

```
                    data/ml_train_daily.csv   (единая обучающая витрина, делает EDA)
                              │
              ┌───────────────┼───────────────────┐
              ▼               ▼                   ▼
      split_data.py     evidence_base.py    (train_common.py — ядро-библиотека)
              │               │                   ▲
              ▼               ▼                   │
      splits/{train,val,test}.csv   selected_features.json  │
              │               └───────────────►  (читает) ───────┘
              │
              │   все скрипты импортируют из train_common.py:
              │   load_split, metrics, METHODS, FEATURES_SELECTED, model_dir, ...
              ▼
   ┌─────────────────────────────────────────────────────────────┐
   │ run_models.py  → ВСЕ методы (наив., ETS/SARIMA, Linear, ML,  │
   │                  HGB/LightGBM/CatBoost, Prophet, MLP, LSTM,   │
   │                  1D-CNN, гибрид ARIMA+HGB)                    │
   │                  → models/<out|in>/<метод>/                  │
   │                    (перебор -> hp_search.json; метрики;      │
   │                    артефакт модели — только при --only)      │
   │ run_nn.py      → LSTM, 1D-CNN (использует run_models)         │
   │ run_hybrid.py  → библиотека гибрида (использует run_models)  │
   └─────────────────────────────────────────────────────────────┘
              │
              ▼   читают результаты моделей (predictions_*.csv / results.json)
   ┌─────────────────────────────────────────────────────────────┐
   │ walk_forward.py              → walk_forward.json                    │
   └─────────────────────────────────────────────────────────────┘
              │
              ▼
   analysis_results_new.ipynb  → агрегирует результаты (сводка метрик,
                                 параметры моделей, графики, balance,
                                 холодный старт — считается прямо здесь)
```

---

## 2. Кто есть кто (кратко)

| Файл | Роль | Входы | Выходы |
|---|---|---|---|
| **train_common.py** | ядро-библиотека, его все импортируют | `splits/*`, `selected_features.json` | ничего (только функции) |
| **split_data.py** | делит витрину на train/val/test (один раз) | `ml_train_daily.csv` | `splits/*.csv` |
| **evidence_base.py** | доказательная база отбора признаков | `splits/train.csv` | `selected_features.json` |
| **run_models.py** | ЕДИНЫЙ файл обучения всех методов (наив. naive_1/naive_7, стат. ETS/SARIMA, Linear, RandomForest, HistGradientBoosting, LightGBM, CatBoost, Prophet, MLP, LSTM, 1D-CNN, гибрид ARIMA+HGB). Перебираемые методы (HistGB, LightGBM, CatBoost, гибрид, LSTM, 1D-CNN) оценивают КАЖДУЮ комбинацию по val и пишут её в `hp_search.json` (**полный набор метрик train/val/test**: WAPE/MAE/RMSE/under%/over% + `rec7_val_wape`); лучшая НЕ выбирается автоматически. Артефакт модели (`model.*` + `enc.joblib`) сохраняется ТОЛЬКО при переобучении выбранной модели через `--only <метод> --params '{...}'` | `splits/*` | `models/<key>/<метод>/*` |
| **run_nn.py** | библиотека глобальных последовательных NN (LSTM, 1D-CNN): плотное окно истории таргета (seq_len) + контекст (календарь/статика/макро); 1-шаг; перебор по val. Используется `run_models.py` | `ml_train_daily.csv` | `hp_search.json`, `models/<key>/<метод>/*` |
| **run_hybrid.py** | библиотека гибрида ARIMA + HGB (используется `run_models.py` и `walk_forward.py`): подгонка ARIMA по ATM, HGB на остатках, 1-шаг (честный, через apply) + рекурсивный 7-дневный прогноз. ARIMA требует ≥120 дней истории у ATM → гибрид структурно не применим к по-настоящему новым ATM (cold start) | `splits/*` | `models/<key>/hybrid_arima_ml/*` |
| **walk_forward.py** | бэктест во времени: HGB и CatBoost (по одной фиксированной конфигурации) vs naive_7 (гибрид — опционально, флаг `--hybrid`) | `ml_train_daily.csv` | `walk_forward.json` |
| **analysis_results_new.ipynb** | аналитический ноутбук: выбор лучшей модели/параметров по `hp_search.json`; прямо в ноутбуке считает разворот остатка (balance) и холодный старт (новые vs зрелые ATM) | `models/*`, `*.json` | визуальный отчёт |

> `analysis_results_new.ipynb` — аналитический ноутбук, агрегирующий результаты всех `*.json` и `models/*` (сводка метрик и графики).

---

## 3. Три «уровня» файлов

**Уровень 1 — данные и признаки (запускаются один раз):**
`split_data.py`, `evidence_base.py`. Их результат — стабильные сплиты и отобранные признаки, которые используют все остальные.

**Уровень 2 — обучение моделей:**
`run_models.py` (все методы), `run_hybrid.py` (гибрид). Результат — `models/<key>/<метод>/` с метриками, прогнозами, артефактом модели и параметрами.

**Уровень 3 — валидация и отчётность:**
`walk_forward.py` (устойчивость во времени). Остаток (balance) и холодный старт (новые vs зрелые ATM)
считаются прямо в аналитическом ноутбуке `analysis_results_new.ipynb` — отдельных скриптов для них не нужно.

---

## 6. Порядок полного воспроизведения (для ноутбука / консоли)

```bash
cd training

# Уровень 1 — один раз
python3 split_data.py            # -> splits/*.csv
python3 evidence_base.py         # -> selected_features.json

# Уровень 2 — обучение (все методы, в т.ч. гибрид, в одном файле)
python3 run_models.py out in     # -> models/<out|in>/<метод>/  (перебор -> hp_search.json)

# Уровень 3 — выбрать лучшую модель/параметры: открыть и выполнить analysis_results_new.ipynb
#   (таблица по hp_search.json: val/test WAPE на каждую комбинацию)

# Уровень 4 — для выбранных лучших моделей проверить устойчивость во времени:
python3 walk_forward.py          # -> walk_forward.json

# Уровень 5 — переобучить лучшую модель на тех же данных/параметрах и сохранить артефакт
#   (появляются прогнозы -> работают balance и холодный старт в ноутбуке):
python3 run_models.py --only catboost --params '{"iterations": 400, "depth": 5}'   # -> артефакт
```

---

## 7. Что можно удалить / что лишнее (аудит)

**Уже удалено (в ходе наведения порядка):**
- **`cold_start_heldout.log`** — лог запуска, программно не использовался.
- **`evaluate_balance.py` / `mvp_report.json`** — разворот остатка (balance) перенесён компактно в `analysis_results_new.ipynb`; отдельный скрипт не нужен.
- **`cold_start_eval.py` / `cold_start_heldout.py` / `cold_start*.json`** — холодный старт считается прямо в `analysis_results_new.ipynb` (секция «Холодный старт»); отдельные скрипты и json больше не нужны.
- **`evidence_base_{out,in}.csv`** — больше не генерируются (evidence_base.py пишет только `selected_features.json`).

Все остальные файлы обязательны и связаны (см. схему выше).

---

*См. также: аналитический ноутбук `training/analysis_results_new.ipynb`, где всё это воспроизводится пошагово с объяснениями.*