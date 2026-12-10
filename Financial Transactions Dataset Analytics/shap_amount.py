"""
shap_amount.py
==============
SHAP-вклад признаков по диапазонам их значений — для интерпретации итоговой модели
эксперимента. Модель не переобучается: используется сохранённая модель основного
варианта (<exp>_main_model_tuned_full.joblib) и датасет этого эксперимента
(exp1, exp3 — общий dataset_v3; exp2, exp4 — dataset_v3_fe с инженерией признаков).

Выборка — как в experiment_core.shap_analysis: весь фрод + 50 000 случайных
легитимных операций (seed 42), отдельно для train и test.

Диапазоны:
  * сумма (amount, amount_abs) — те же, что в разведочном анализе (шаг 6 eda_analysis.py);
  * бинарные признаки — значения 0 / 1 / пропуск; час операции — по каждому часу;
  * счётчики операций (card_tx_1h, card_tx_24h, card_errors_24h) — 0, 1, 2, 3–4, 5–9, ≥ 10;
  * остальные числовые — квинтили по выборке train (те же границы применяются к test);
    признаки-счётчики с малым числом значений — по отдельным значениям (0, 1, 2, ...).

Запуск:
    python shap_amount.py                          # эксп. 1: amount
    python shap_amount.py --exp exp2               # эксп. 2: amount_abs
    python shap_amount.py --exp exp2 --new         # эксп. 2: все 18 новых признаков
    python shap_amount.py --exp exp2 --feature hour

Результат (папка результатов эксперимента + вывод в консоль):
    <exp>_main_shap_<feature>_bins.csv      — один признак
    <exp>_main_shap_new_features_bins.csv   — режим --new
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
FE_EXPERIMENTS = ("exp2", "exp4")        # эксперименты с инженерией признаков
COUNT_FEATURES = ("card_tx_1h", "card_tx_24h", "card_errors_24h")
MAX_DISTINCT = 6                         # признак с ≤ 6 значениями (кроме пропуска) — по значениям


def load_experiment_data(exp: str):
    if exp in FE_EXPERIMENTS:
        import fe_features
        return fe_features.load_fe_data()
    return load_prepared_data(str(_default_dataset_dir()))


def _fmt(v: float) -> str:
    return f"{v:.4g}".replace(".", ",")


def make_binner(feature: str, train_values: np.ndarray):
    """Функция значения -> метка диапазона; границы задаются по выборке train."""
    v = train_values[~np.isnan(train_values)]
    if feature in ("amount", "amount_abs"):
        labels = LABELS if feature == "amount" else ["0"] + LABELS[1:]
        return lambda x: pd.cut(x, EDGES, labels=labels).astype(object), labels
    if feature in COUNT_FEATURES:            # счётчики операций: 0, 1, 2, 3–4, 5–9, ≥ 10
        edges = [-np.inf, 0, 1, 2, 4, 9, np.inf]
        labels = ["0", "1", "2", "3–4", "5–9", "≥ 10"]
        return lambda x: pd.cut(x, edges, labels=labels).astype(object), labels
    uniq = np.unique(v)
    if feature == "hour" or len(uniq) <= MAX_DISTINCT:
        # по отдельным значениям; значения, которых нет в train, — в «прочие»
        labels = [_fmt(u) for u in uniq]
        mapping = dict(zip(uniq, labels))
        return lambda x: np.array([mapping.get(a, "прочие") if a == a else None for a in x], dtype=object), labels
    edges = np.unique(np.quantile(v, np.linspace(0, 1, 6)))
    edges[0], edges[-1] = -np.inf, np.inf
    k = len(edges) - 1
    labels = [f"≤ {_fmt(b)}" if i == 0 else f"> {_fmt(a)}" if i == k - 1 else f"{_fmt(a)} … {_fmt(b)}"
              for i, (a, b) in enumerate(zip(edges[:-1], edges[1:]))]
    return lambda x: pd.cut(x, edges, labels=labels).astype(object), labels


def bin_table(feature, binner, labels, x, shap, y, part) -> pd.DataFrame:
    b = binner(x)
    b = np.where(pd.isna(b), "пропуск", b)
    df = pd.DataFrame({"range": b, "shap": shap, "y": y})
    order = labels + [c for c in ("прочие", "пропуск") if (df["range"] == c).any()]
    g = df.groupby("range").agg(n=("shap", "size"), fraud=("y", "sum"), mean_shap=("shap", "mean"))
    g["fraud_share_in_sample_pct"] = g["fraud"] / g["n"] * 100
    g["mean_shap_legit"] = df[df.y == 0].groupby("range")["shap"].mean()
    g["mean_shap_fraud"] = df[df.y == 1].groupby("range")["shap"].mean()
    g["odds_multiplier"] = np.exp(g["mean_shap"])
    g = g.reindex([o for o in order if o in g.index]).reset_index()
    g.insert(0, "part", part)
    g.insert(0, "feature", feature)
    return g


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", default="exp1", help="имя эксперимента (exp1, exp2, ...)")
    parser.add_argument("--feature", default=None,
                        help="числовой признак (по умолчанию amount; для exp2/exp4 — amount_abs)")
    parser.add_argument("--new", action="store_true", help="все новые признаки инженерии (exp2 / exp4)")
    parser.add_argument("--quick", action="store_true", help="результаты быстрого прогона (папка *_quick)")
    args = parser.parse_args()

    exp_dir = Path(RESULT_DIR) / (f"{args.exp}_{DATASET_VERSION}" + ("_quick" if args.quick else ""))
    model_path = exp_dir / f"{args.exp}_main_model_tuned_full.joblib"
    if not model_path.exists():
        raise SystemExit(f"Нет сохранённой модели {model_path}: запустите train_{args.exp}.py --main-only")
    model = joblib.load(model_path)
    data = load_experiment_data(args.exp)

    if args.new:
        if args.exp not in FE_EXPERIMENTS:
            raise SystemExit("--new — только для экспериментов с инженерией признаков (exp2, exp4)")
        from fe_features import NEW_FEATURES
        features, tag = list(NEW_FEATURES), "new_features"
    else:
        f = args.feature or ("amount_abs" if args.exp in FE_EXPERIMENTS else "amount")
        features, tag = [f], f
    missing = [f for f in features if f not in data.train_df.columns]
    if missing:
        raise SystemExit(f"Нет признаков в датасете эксперимента {args.exp}: {missing}")

    samples = {}
    for part in ("train", "test"):
        X, y = getattr(data, f"{part}_df"), getattr(data, f"y_{part}")
        idx = _shap_sample(y, N_LEGIT, SEED)
        Xs, ys = X.iloc[idx], y[idx]
        _, sv, _ = shap_values(model, Xs)
        samples[part] = (Xs, sv, ys)
        print(f"SHAP {part}: {len(ys):,} операций (фрод {int(ys.sum()):,})", flush=True)

    rows = []
    for f in features:
        binner, labels = make_binner(f, samples["train"][0][f].to_numpy(dtype=float))
        for part, (Xs, sv, ys) in samples.items():
            rows.append(bin_table(f, binner, labels, Xs[f].to_numpy(dtype=float), sv[f].to_numpy(), ys, part))

    out = pd.concat(rows, ignore_index=True).round(4)
    path = exp_dir / f"{args.exp}_main_shap_{tag}_bins.csv"
    out.to_csv(path, index=False, encoding="utf-8-sig")
    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.max_rows", 1000):
        for f in features:
            print(f"\n=== {f} ===")
            print(out[out["feature"] == f].drop(columns="feature").to_string(index=False))
    print(f"\nСредний SHAP — в лог-шансах; odds_multiplier = exp(mean_shap): во сколько раз в среднем "
          f"меняются шансы мошенничества относительно базового значения модели. fraud_share_in_sample_pct — "
          f"доля фрода в выборке SHAP (весь фрод + 50 000 легитимных), а не в исходных данных.\nСохранено: {path}")


if __name__ == "__main__":
    main()