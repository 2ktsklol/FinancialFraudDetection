"""
collect_oof.py
==============
Повторная кросс-валидация лучших (подобранных) конфигураций экспериментов 1–4 с сохранением
out-of-fold предсказаний на проверочных окнах. Нужна для раздела D комплексного анализа:
доля найденного фрода на валидации отдельно для онлайн-операций, операций по магнитной
полосе и по чипу (проверка механизма влияния SMOTE).

Конфигурация каждого эксперимента берётся из <exp>_main_results.csv (столбец Params),
окна и данные — те же, что в эксперименте (тот же random_state), поэтому PR-AUC по фолдам
должен совпасть с сохранённым; скрипт это проверяет.

Запуск (после всех экспериментов):
    python collect_oof.py                     # все четыре эксперимента (~1–1,5 ч)
    python collect_oof.py --exps exp1 exp3    # выборочно

Результат: RESULT_DIR/<exp>_v3/<exp>_oof.npz
    oof_y, oof_p, oof_fold, row (номер строки train), use_chip (код), use_chip_levels,
    online (merchant_state — пропуск), italy (мерчант в Италии)
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from experiment_core import RunSettings, cross_validate, load_data, log, make_windows

DATASET_VERSION = "v3"


def get_configs(ratio: float, k: int) -> dict:
    import train_exp1
    import train_exp2
    import train_exp3
    import train_exp4
    return {"exp1": train_exp1.CONFIG, "exp2": train_exp2.CONFIG,
            "exp3": train_exp3.build_config(ratio, k), "exp4": train_exp4.build_config(ratio, k)}


def main():
    ap = argparse.ArgumentParser(description="OOF-предсказания лучших конфигураций экспериментов 1–4")
    ap.add_argument("--exps", nargs="+", default=["exp1", "exp2", "exp3", "exp4"])
    ap.add_argument("--ratio", type=float, default=0.1, help="пропорция SMOTE-NC эксп. 3–4")
    ap.add_argument("--k-neighbors", type=int, default=5)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--result-dir", default=None)
    args = ap.parse_args()

    if args.result_dir:
        root = Path(args.result_dir)
    else:
        from config import RESULT_DIR
        root = Path(RESULT_DIR)
    s = RunSettings(n_jobs=args.n_jobs)
    cfgs = get_configs(args.ratio, args.k_neighbors)
    t_all = time.time()
    for e in args.exps:
        cfg = cfgs[e]
        d = root / f"{e}_{DATASET_VERSION}"
        f = next((d / n for n in (f"{e}_main_results.csv", f"{e}_results.csv") if (d / n).exists()), None)
        if f is None:
            log(f"[ВНИМАНИЕ] нет результатов {e} в {d} — пропуск")
            continue
        res = pd.read_csv(f)
        row = res[(res["Variant"] == "tuned") & (res["Train"] == "full")].iloc[0]
        params = json.loads(row["Params"])
        log("=" * 78 + f"\n  {e}: повторная CV подобранной конфигурации с сохранением OOF\n" + "=" * 78)
        log(f"  параметры: {params}")
        data = load_data(s, None, False, loader=cfg.data_loader)
        wins = make_windows(data.dates_train, s.window_train, s.window_val, s.window_step)
        t0 = time.time()
        cv = cross_validate(cfg, params, data.train_df, data.y_train, wins, s, collect_oof=True)
        log(f"  CV PR-AUC = {cv['mean']:.4f} ± {cv['std']:.4f} [{(time.time() - t0) / 60:.1f} мин]")

        used = [w for w in wins if data.y_train[w.tr].sum() and data.y_train[w.va].sum()]
        rows = np.concatenate([np.arange(w.va.start, w.va.stop) for w in used]).astype(np.int32)
        if len(rows) != len(cv["oof_y"]) or not np.array_equal(data.y_train[rows], cv["oof_y"]):
            raise RuntimeError("строки OOF не совпали с проверочными окнами")
        X = data.train_df.iloc[rows]
        uc = X["use_chip"].astype("category")
        ms = X["merchant_state"].astype("object")

        # Проверка воспроизводимости: PR-AUC по фолдам против сохранённого в эксперименте
        fm = next((d / n for n in (f"{e}_main_cv_fold_metrics.csv", f"{e}_cv_fold_metrics.csv")
                   if (d / n).exists()), None)
        if fm is not None:
            b = pd.read_csv(fm)
            b = b[(b["variant"] == "tuned") & pd.to_numeric(b["fold"], errors="coerce").notna()]
            saved = dict(zip(b["fold"].astype(float).astype(int), b["pr_auc"].astype(float)))
            diffs = [abs(f_["pr_auc"] - saved[f_["fold"]]) for f_ in cv["folds"]
                     if f_.get("pr_auc") is not None and f_["fold"] in saved]
            if diffs:
                log(f"  проверка: максимальное отличие PR-AUC фолда от сохранённого = {max(diffs):.4f}"
                    + ("" if max(diffs) < 0.002 else "  [ВНИМАНИЕ] результаты не воспроизвелись точно"))

        out = d / f"{e}_oof.npz"
        np.savez_compressed(out, oof_y=cv["oof_y"].astype(np.int8), oof_p=cv["oof_p"].astype(np.float32),
                            oof_fold=cv["oof_fold"], row=rows, use_chip=uc.cat.codes.to_numpy().astype(np.int8),
                            use_chip_levels=np.array([str(c) for c in uc.cat.categories]),
                            online=ms.isna().to_numpy(), italy=(ms == "Italy").to_numpy())
        log(f"  сохранено: {out}")
    log(f"\n[INFO] Готово [всего {(time.time() - t_all) / 60:.1f} мин]")


if __name__ == "__main__":
    main()