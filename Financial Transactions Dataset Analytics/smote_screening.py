"""
smote_screening.py
==================
Предварительный выбор пропорции SMOTE-NC для эксперимента 3 (без подбора гиперпараметров).

Сравниваются на тех же 15 окнах скользящей валидации, что и в эксп. 1–2:
    none   без балансировки (точка отсчёта)
    0.1    SMOTE-NC, пропорция 1:10 (фрод : легитимные)
    1      SMOTE-NC, пропорция 1:1

Гиперпараметры XGBoost во всех вариантах одинаковы: подобранная конфигурация эксперимента 1
(тот же набор признаков) с scale_pos_weight = 1, как будет в эксп. 3. k_neighbors = 5.

Для каждого варианта: PR-AUC по окнам (среднее ± ст. откл.), PR-AUC и F1 по объединённым
OOF-предсказаниям (порог — максимум F1), время, число синтетических операций, доля операций
с ошибками у реального фрода и у синтетики, критерий Уилкоксона по окнам относительно
варианта без балансировки.

Запуск:
    python smote_screening.py                         # все 3 варианта (~20–40 мин)
    python smote_screening.py --variants none 0.1 0.25 1
    python smote_screening.py --quick                 # проверка на 10% строк

Результаты: RESULT_DIR/smote_screening_v3[_quick]
    smote_screening_summary.csv, smote_screening_folds.csv, smote_screening_log.txt
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from default_preprocess_data import DATASET_VERSION
from experiment_core import (ExperimentConfig, RunSettings, best_f1_threshold, cross_validate, load_data,
                             log, make_windows, subsample_quick, threshold_metrics)
from smote_sampler import TabularSMOTE, make_sampler

DEFAULT_VARIANTS = ["none", "0.1", "1"]


def exp1_params(result_root: Path, quick: bool = False) -> dict:
    d = result_root / f"exp1_{DATASET_VERSION}"
    dirs = ([result_root / f"exp1_{DATASET_VERSION}_quick"] if quick else []) + [d]
    for f in (dd / name for dd in dirs for name in ("exp1_main_results.csv", "exp1_results.csv")):
        if f.exists():
            r = pd.read_csv(f)
            r = r[(r["Variant"] == "tuned") & (r["Train"] == "full")]
            if len(r):
                p = json.loads(r["Params"].iloc[0])
                log(f"[PARAMS] подобранная конфигурация эксперимента 1 из {f.name}")
                return p
    raise SystemExit(f"Нет результатов эксперимента 1 в {d}: запустите train_exp1.py --main-only")


def parse_variant(v: str):
    return None if v == "none" else float(v)


def label(v: str) -> str:
    ratio = parse_variant(v)
    if ratio is None:
        return "без балансировки"
    return "SMOTE-NC " + ("1:1" if ratio >= 1 else f"1:{1 / ratio:g}")


def main():
    ap = argparse.ArgumentParser(description="Предварительный выбор пропорции SMOTE-NC")
    ap.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS, help="none и/или пропорции фрод:легитимные (0.1 = 1:10)")
    ap.add_argument("--k-neighbors", type=int, default=5)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()

    from config import RESULT_DIR
    root = Path(RESULT_DIR)
    out = root / (f"smote_screening_{DATASET_VERSION}" + ("_quick" if args.quick else ""))
    out.mkdir(parents=True, exist_ok=True)

    s = RunSettings(quick=args.quick, n_jobs=args.n_jobs)
    data = load_data(s)
    if args.quick:
        subsample_quick(data, s)
    wins = make_windows(data.dates_train, s.window_train, s.window_val, s.window_step)
    params = exp1_params(root, args.quick)
    params["scale_pos_weight"] = 1.0
    log(f"[PARAMS] {params}")
    log(f"[DATA] train {len(data.y_train):,} (фрод {int(data.y_train.sum()):,}); окон {len(wins)}")

    summary, folds = [], []
    for v in args.variants:
        ratio = parse_variant(v)
        log(f"\n=== {label(v)} ===")
        sampler = (lambda p, r=ratio: make_sampler(r, args.k_neighbors, s.random_state, verbose=True)) \
            if ratio else None
        cfg = ExperimentConfig(name=f"screen_{v}", title=label(v), sampler=sampler)
        TabularSMOTE.history.clear()
        t0 = time.time()
        res = cross_validate(cfg, params, data.train_df, data.y_train, wins, s, collect_oof=True)
        sec = time.time() - t0
        thr, _ = best_f1_threshold(res["oof_y"], res["oof_p"])
        m = threshold_metrics(res["oof_y"], res["oof_p"], thr)
        fold_f1 = []
        for f in np.unique(res["oof_fold"]):
            sel = res["oof_fold"] == f
            fold_f1.append(threshold_metrics(res["oof_y"][sel], res["oof_p"][sel], thr)["f1"])
        hist = pd.DataFrame(TabularSMOTE.history)
        row = {"variant": v, "label": label(v), "CV PR-AUC mean": res["mean"], "CV PR-AUC std": res["std"],
               "CV PR-AUC min": res["min"], "OOF PR-AUC": average_precision_score(res["oof_y"], res["oof_p"]),
               "threshold": thr, "OOF Precision": m["precision"], "OOF Recall": m["recall"], "OOF F1": m["f1"],
               "F1 mean (folds)": float(np.mean(fold_f1)), "F1 std (folds)": float(np.std(fold_f1)),
               "minutes": sec / 60,
               "synthetic per fold": float(hist["n_synthetic"].mean()) if len(hist) else 0.0,
               "smote seconds per fold": float(hist["seconds"].mean()) if len(hist) else 0.0}
        for k in ("real_fraud", "synthetic"):
            row[f"with errors {k}, %"] = float(hist[f"errors_{k}"].mean() * 100) if len(hist) and f"errors_{k}" in hist else np.nan
        summary.append(row)
        for fr in res["folds"]:
            folds.append({"variant": v, "fold": fr["fold"], "val_period": fr["val_period"],
                          "fraud_val": fr["fraud_val"], "pr_auc": fr["pr_auc"], "seconds": fr.get("seconds")})
        log(f"  {label(v)}: PR-AUC {res['mean']:.4f} ± {res['std']:.4f} | OOF PR-AUC {row['OOF PR-AUC']:.4f} | "
            f"порог {thr:.4f}: P {m['precision']:.4f} R {m['recall']:.4f} F1 {m['f1']:.4f} | {sec / 60:.1f} мин")
        pd.DataFrame(summary).round(4).to_csv(out / "smote_screening_summary.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(folds).to_csv(out / "smote_screening_folds.csv", index=False, encoding="utf-8-sig")

    # Парное сравнение по окнам с вариантом без балансировки
    sm = pd.DataFrame(summary)
    fd = pd.DataFrame(folds).pivot(index="fold", columns="variant", values="pr_auc")
    if "none" in fd:
        try:
            from scipy.stats import wilcoxon
        except ImportError:
            wilcoxon = None
        for v in fd.columns:
            if v == "none":
                continue
            d = fd[v] - fd["none"]
            p = float(wilcoxon(fd[v], fd["none"]).pvalue) if wilcoxon and (d != 0).any() else np.nan
            sm.loc[sm["variant"] == v, "diff vs none"] = d.mean()
            sm.loc[sm["variant"] == v, "folds better"] = int((d > 0).sum())
            sm.loc[sm["variant"] == v, "Wilcoxon p"] = p
    sm.round(4).to_csv(out / "smote_screening_summary.csv", index=False, encoding="utf-8-sig")
    fd.round(4).to_csv(out / "smote_screening_folds_wide.csv", encoding="utf-8-sig")
    log("\n" + "=" * 78 + "\n  ИТОГ ПРЕДВАРИТЕЛЬНОГО СРАВНЕНИЯ (одинаковые гиперпараметры, 15 окон)\n" + "=" * 78)
    cols = ["label", "CV PR-AUC mean", "CV PR-AUC std", "OOF PR-AUC", "OOF F1", "diff vs none", "folds better",
            "Wilcoxon p", "minutes", "synthetic per fold", "with errors real_fraud, %", "with errors synthetic, %"]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        log(sm[[c for c in cols if c in sm]].round(4).to_string(index=False))
    log(f"\n[INFO] Результаты: {out}")


if __name__ == "__main__":
    main()