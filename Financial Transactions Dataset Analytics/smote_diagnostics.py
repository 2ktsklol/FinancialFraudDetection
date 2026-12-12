"""
smote_diagnostics.py
====================
Как SMOTE-NC меняет состав мошеннических операций: сравнение реального фрода
и синтетического фрода по категориальным признакам и числовым признакам.

SMOTE-NC запускается так же, как при финальном обучении эксперимента (весь train,
та же пропорция, k = 5, random_state = 42, тот же XGBEncoder), модель не обучается.

Запуск:
    python smote_diagnostics.py --ratio 0.1                            # эксп. 3, весь train
    python smote_diagnostics.py --ratio 0.1 --part window              # эксп. 3, последнее окно
    python smote_diagnostics.py --exp exp4 --ratio 0.1                 # эксп. 4 (FE), весь train
    python smote_diagnostics.py --exp exp4 --ratio 0.1 --part window   # эксп. 4, последнее окно

Результат (RESULT_DIR/<exp>_v3 + вывод в консоль):
    <exp>_smote_diag_<part>_categories.csv — доли значений use_chip, merchant_state, mcc,
        card_has_chip, card_card_type, комбинации ошибок (для exp4 также бинарных признаков
        is_* ) у реального и синтетического фрода
    <exp>_smote_diag_<part>_numeric.csv    — квартили числовых признаков и доля пропусков
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from default_preprocess_data import DATASET_VERSION
from experiment_core import RunSettings, last_window, load_data
from model_encoders import ERROR_FEATURES, XGBEncoder
from smote_sampler import FE_BINARY_FEATURES, TabularSMOTE

CAT_TOP = {"use_chip": 5, "merchant_state": 12, "mcc": 12, "card_has_chip": 3, "card_card_type": 4}


def _label(v) -> str:
    if pd.isna(v):
        return "(пропуск)"
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))          # бинарные признаки: 0 / 1
    return str(v)


def share_table(real: pd.Series, syn: pd.Series, feature: str, top: int) -> pd.DataFrame:
    r = real.astype("object").map(_label).value_counts(normalize=True)
    s = syn.astype("object").map(_label).value_counts(normalize=True)
    t = pd.DataFrame({"real_fraud_pct": r * 100, "synthetic_fraud_pct": s * 100}).fillna(0.0)
    t["ratio_syn_to_real"] = t["synthetic_fraud_pct"] / t["real_fraud_pct"].replace(0, np.nan)
    keep = set(t.sort_values("real_fraud_pct", ascending=False).head(top).index) | \
        set(t.sort_values("synthetic_fraud_pct", ascending=False).head(top).index)
    for v in ("Italy", "Haiti", "(пропуск)"):
        if v in t.index:
            keep.add(v)
    t = t.loc[sorted(keep, key=lambda v: -t.loc[v, "real_fraud_pct"])]
    t.insert(0, "value", t.index.astype(str))
    t.insert(0, "feature", feature)
    return t.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratio", type=float, required=True)
    ap.add_argument("--k-neighbors", type=int, default=5)
    ap.add_argument("--part", choices=("full", "window"), default="full")
    ap.add_argument("--exp", choices=("exp3", "exp4"), default="exp3",
                    help="exp3 — общий датасет (31 признак), exp4 — датасет с FE (41 признак)")
    args = ap.parse_args()

    from config import RESULT_DIR
    s = RunSettings()
    fe = args.exp == "exp4"
    if fe:
        import fe_features
        data = load_data(s, loader=fe_features.load_fe_data)
    else:
        data = load_data(s)
    X, y = data.train_df, data.y_train
    if args.part == "window":
        w, w_from, w_to = last_window(data.dates_train, s.window_train)
        X, y = X.iloc[w], y[w]
        print(f"[DATA] последнее окно {w_from} — {w_to}", flush=True)
    print(f"[DATA] {args.part}: {len(y):,} операций, фрод {int(y.sum()):,}", flush=True)

    Xe = XGBEncoder().fit(X, y).transform(X)
    sm = TabularSMOTE(sampling_strategy=args.ratio, k_neighbors=args.k_neighbors, cache=False, verbose=True,
                      binary_features=FE_BINARY_FEATURES if fe else (), derived="fe" if fe else None)
    Xr, yr = sm.fit_resample(Xe, y)
    n0 = len(Xe)
    real, syn = Xe[y == 1], Xr.iloc[n0:]
    print(f"[SMOTE-NC] реального фрода {len(real):,}, синтетического {len(syn):,}", flush=True)

    cat_top = dict(CAT_TOP, **({b: 3 for b in FE_BINARY_FEATURES} if fe else {}))
    rows = [share_table(real[f], syn[f], f, top) for f, top in cat_top.items() if f in Xe]
    combo = lambda d: d[ERROR_FEATURES].astype(int).astype(str).agg("".join, axis=1).map(
        lambda b: "без ошибок" if "1" not in b else "+".join(e.replace("err_", "") for e, v in zip(ERROR_FEATURES, b) if v == "1"))
    rows.append(share_table(combo(real), combo(syn), "errors", 6))
    cats = pd.concat(rows, ignore_index=True)

    num_cols = [c for c in Xe.columns if c not in cat_top and c not in ERROR_FEATURES
                and not isinstance(Xe[c].dtype, pd.CategoricalDtype)]
    nums = []
    for c in num_cols:
        a, b = real[c].astype(float), syn[c].astype(float)
        nums.append({"feature": c, "real_q25": a.quantile(.25), "real_median": a.median(), "real_q75": a.quantile(.75),
                     "syn_q25": b.quantile(.25), "syn_median": b.median(), "syn_q75": b.quantile(.75),
                     "real_missing_pct": a.isna().mean() * 100, "syn_missing_pct": b.isna().mean() * 100})
    nums = pd.DataFrame(nums)

    out = Path(RESULT_DIR) / f"{args.exp}_{DATASET_VERSION}"
    out.mkdir(parents=True, exist_ok=True)
    cats.round(3).to_csv(out / f"{args.exp}_smote_diag_{args.part}_categories.csv", index=False, encoding="utf-8-sig")
    nums.round(3).to_csv(out / f"{args.exp}_smote_diag_{args.part}_numeric.csv", index=False, encoding="utf-8-sig")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        for f in cats["feature"].unique():
            print(f"\n=== {f} (доля среди мошеннических операций, %) ===")
            print(cats[cats.feature == f].drop(columns="feature").round(2).to_string(index=False))
        print("\n=== числовые признаки: квартили и доля пропусков у реального и синтетического фрода ===")
        print(nums.round(2).to_string(index=False))
    if getattr(sm, "derived_fixes_", None):
        print("\nПересчитано у синтетики (строк):", sm.derived_fixes_)
    print(f"\nСохранено: {out}")


if __name__ == "__main__":
    main()