#!/usr/bin/env python3
"""Генерирует ЕДИНЫЕ хронологические сплиты train/val/test из ml_train_daily.

Один раз создаёт data/../training/splits/*.csv — ими пользуются ВСЕ методы,
чтобы сравнение было честным (одинаковые границы и порядок строк).
"""
from __future__ import annotations
from train_common import load_mart, save_splits, make_splits

if __name__ == "__main__":
    df = load_mart()
    train, val, test = save_splits(df)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        print(f"{name}: {part.shape}, даты {part['date'].min().date()} .. {part['date'].max().date()}")