"""
shap_amount.py
==============
SHAP-вклад суммы операции (amount) по диапазонам сумм — для интерпретации
итоговой модели эксперимента. Модель не переобучается: используется сохранённая
модель основного варианта (<exp>_main_model_tuned_full.joblib).

Диапазоны — те же, что в разведочном анализе (шаг 6 eda_analysis.py).
Выборка — как в experiment_core.shap_analysis: весь фрод + 50 000 случайных
легитимных операций (seed 42).

Запуск:
    python shap_amount.py                 # эксперимент 1 (папка exp1_v3)
    python shap_amount.py --exp exp2      # другой эксперимент

Результат: <exp>_main_shap_amount_bins.csv в папке результатов эксперимента + вывод в консоль.
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from config import RESULT_DIR
from default_preprocess_data import DATASET_VERSION, _default_dataset_dir, load_prepared_data
from experiment_core import _shap_sample, shap_values

EDGES = [-np.inf, 0, 1, 5, 10, 25, 50, 100, 200, 500, 1000, np.inf]
LABELS = ["≤ 0", "0–1", "1–5", "5–10", "10–25", "25–50", "50–100", "100–200", "200–500", "500–1000", "> 1000"]
SEED, N_LEGIT = 42, 50_000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", default="exp1", help="имя эксперимента (exp1, exp2, ...)")
    parser.add_argument("--feature", default="amount", help="числовой признак (по умолчанию amount)")
    args = parser.parse_args()

    exp_dir = Path(RESULT_DIR) / f"{args.exp}_{DATASET_VERSION}"
    model_path = exp_dir / f"{args.exp}_main_model_tuned_full.joblib"
    if not model_path.exists():
        raise SystemExit(f"Нет сохранённой модели {model_path}: запустите train_{args.exp}.py --main-only")
    model = joblib.load(model_path)
    data = load_prepared_data(str(_default_dataset_dir()))

    rows = []
    for part in ("train", "test"):
        X, y = getattr(data, f"{part}_df"), getattr(data, f"y_{part}")
        idx = _shap_sample(y, N_LEGIT, SEED)
        Xs, ys = X.iloc[idx], y[idx]
        _, sv, _ = shap_values(model, Xs)
        f = args.feature
        df = pd.DataFrame({"bin": pd.cut(Xs[f].to_numpy(dtype=float), EDGES, labels=LABELS),
                           "shap": sv[f].to_numpy(), "y": ys})
        g = df.groupby("bin", observed=False).agg(
            n=("shap", "size"), fraud=("y", "sum"), mean_shap=("shap", "mean"))
        g["mean_shap_legit"] = df[df.y == 0].groupby("bin", observed=False)["shap"].mean()
        g["mean_shap_fraud"] = df[df.y == 1].groupby("bin", observed=False)["shap"].mean()
        g["odds_multiplier"] = np.exp(g["mean_shap"])
        g = g.reset_index().rename(columns={"bin": f"{f}_range_usd"})
        g.insert(0, "part", part)
        rows.append(g)

    out = pd.concat(rows, ignore_index=True).round(4)
    path = exp_dir / f"{args.exp}_main_shap_{args.feature}_bins.csv"
    out.to_csv(path, index=False, encoding="utf-8-sig")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(out.to_string(index=False))
    print(f"\nСредний SHAP — в лог-шансах; odds_multiplier = exp(mean_shap): во сколько раз в среднем "
          f"меняются шансы мошенничества относительно базового значения модели.\nСохранено: {path}")


if __name__ == "__main__":
    main()