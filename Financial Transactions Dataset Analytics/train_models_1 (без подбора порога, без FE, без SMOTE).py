"""
train_stage3.py
===============
Эксперимент 1: обучение и тестирование моделей без инженерии признаков и без
SMOTE, с подбором гиперпараметров.

Модели: Logistic Regression, Random Forest, XGBoost.
Данные: одна и та же матрица признаков для всех моделей (default_preprocess_data.py).

Схема подбора гиперпараметров (test используется один раз, в самом конце):
    1. Поиск (Optuna, TPE) на равномерной случайной подвыборке train
       (HPO_SAMPLE_FRACTION). Внутри подвыборки — TimeSeriesSplit.
       Целевая метрика подбора — средний PR-AUC по фолдам.
    2. Лучшие TOP_K_FULL конфигураций перепроверяются на ПОЛНОМ train той же
       схемой валидации (TimeSeriesSplit); выбирается лучшая по среднему PR-AUC.
    3. Порог классификации подбирается по out-of-fold предсказаниям выбранной
       конфигурации (максимум F1) — без обращения к test.
    4. Выбранная конфигурация обучается на всём train и один раз оценивается
       на test.

Для оценки эффекта подбора те же шаги выполняются для гиперпараметров по
умолчанию («default»): те же фолды, тот же порог-подбор, та же оценка на test.

Основная метрика — PR-AUC (Average Precision), не зависит от порога. Precision,
Recall и F1 приводятся при пороге 0,5 и при пороге, подобранном на валидации.

Взвешивание классов (class_weight / scale_pos_weight) — гиперпараметр. Это не
SMOTE: данные не изменяются.

Запуск:
    python train_stage3.py                  # все модели
    python train_stage3.py --models xgb rf  # выбранные (lr, rf, xgb)
    python train_stage3.py --quick          # быстрая проверка работоспособности

Нужны пакеты: scikit-learn, xgboost, optuna.
Подбор возобновляемый: история попыток хранится в SQLite (RESULT_DIR/optuna_exp1.db).
"""

import argparse
import json
import os
import time
import warnings

import numpy as np
import pandas as pd

try:
    import optuna
except ImportError as exc:  # понятное сообщение вместо трейсбека
    raise SystemExit("Не установлен optuna: выполните  pip install optuna") from exc

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from default_preprocess_data import prepare_data


# =============================================================================
# 1. КОНФИГУРАЦИЯ
# =============================================================================

RANDOM_STATE = 42
TEST_CUTOFF_YEAR = 2018          # граница train/test по времени
CV_FOLDS = 4                     # число фолдов TimeSeriesSplit
HPO_SAMPLE_FRACTION = 0.25       # доля train для поиска гиперпараметров
TOP_K_FULL = 3                   # сколько лучших конфигураций перепроверять на полном train
N_TRIALS = {"lr": 20, "rf": 20, "xgb": 40}
XGB_DEVICE = "cpu"               # "cuda" — если есть GPU и xgboost с поддержкой CUDA
DECISION_THRESHOLD = 0.5         # порог для сопоставимых Precision/Recall/F1

LR, RF, XGB = "Logistic Regression", "Random Forest", "XGBoost"
MODEL_KEYS = {"lr": LR, "rf": RF, "xgb": XGB}

# Гиперпараметры по умолчанию (точка сравнения «до подбора»)
DEFAULT_PARAMS = {
    LR:  {"C": 1.0, "class_weight": "balanced"},
    RF:  {"n_estimators": 100, "max_depth": 20, "min_samples_leaf": 1,
          "max_features": "sqrt", "max_samples": 1.0, "class_weight": "balanced_subsample"},
    XGB: {"n_estimators": 100, "max_depth": 6, "learning_rate": 0.1,
          "scale_pos_weight": "auto"},        # auto = n_legit / n_fraud по обучающей части
}


def log(msg: str = "") -> None:
    print(msg, flush=True)


# =============================================================================
# 2. МОДЕЛИ
# =============================================================================

def _cw(value):
    return None if value in (None, "none") else value


def make_model(name: str, params: dict, y_fit: np.ndarray, n_numeric: int):
    """Создаёт необученную модель. y_fit нужен только для scale_pos_weight='auto'."""
    p = dict(params)

    if name == LR:
        # Масштабируются только числовые столбцы (они первые в матрице);
        # one-hot и индикаторы остаются как есть. Скейлер обучается внутри fit,
        # то есть только на обучающей части каждого фолда.
        prep = ColumnTransformer(
            [("num", StandardScaler(), list(range(n_numeric)))],
            remainder="passthrough", sparse_threshold=0.0,
        )
        clf = LogisticRegression(
            C=p["C"], class_weight=_cw(p["class_weight"]),
            solver="lbfgs", max_iter=1000, tol=1e-3, random_state=RANDOM_STATE,
        )
        return Pipeline([("prep", prep), ("clf", clf)])

    if name == RF:
        return RandomForestClassifier(
            n_estimators=int(p["n_estimators"]), max_depth=int(p["max_depth"]),
            min_samples_leaf=int(p["min_samples_leaf"]), max_features=p["max_features"],
            max_samples=float(p["max_samples"]) if float(p["max_samples"]) < 1.0 else None,
            class_weight=_cw(p["class_weight"]),
            random_state=RANDOM_STATE, n_jobs=-1,
        )

    if name == XGB:
        spw = p.get("scale_pos_weight", 1.0)
        if spw == "auto":
            spw = float((y_fit == 0).sum() / max((y_fit == 1).sum(), 1))
        kwargs = dict(
            n_estimators=int(p["n_estimators"]), max_depth=int(p["max_depth"]),
            learning_rate=float(p["learning_rate"]), scale_pos_weight=float(spw),
            subsample=float(p.get("subsample", 1.0)),
            colsample_bytree=float(p.get("colsample_bytree", 1.0)),
            min_child_weight=float(p.get("min_child_weight", 1.0)),
            reg_lambda=float(p.get("reg_lambda", 1.0)),
            gamma=float(p.get("gamma", 0.0)),
            eval_metric="aucpr", tree_method="hist",
            random_state=RANDOM_STATE, n_jobs=-1, verbosity=0,
        )
        if XGB_DEVICE != "cpu":
            kwargs["device"] = XGB_DEVICE
        return XGBClassifier(**kwargs)

    raise ValueError(name)


def suggest_params(name: str, trial: "optuna.Trial", spw_max: float) -> dict:
    """Пространство поиска. Границы RF ограничены, чтобы деревья помещались в память."""
    if name == LR:
        return {
            "C": trial.suggest_float("C", 1e-4, 1e2, log=True),
            "class_weight": trial.suggest_categorical("class_weight", ["none", "balanced"]),
        }
    if name == RF:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 200, step=50),
            "max_depth": trial.suggest_int("max_depth", 8, 24),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 100, log=True),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3]),
            "max_samples": trial.suggest_float("max_samples", 0.3, 1.0),
            "class_weight": trial.suggest_categorical("class_weight", ["none", "balanced_subsample"]),
        }
    if name == XGB:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 50.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, spw_max, log=True),
        }
    raise ValueError(name)


# =============================================================================
# 3. ВАЛИДАЦИЯ (TimeSeriesSplit)
# =============================================================================

def _span(dates, sl: slice) -> str:
    d = pd.Series(pd.to_datetime(dates[sl]))
    return f"{d.min().date()} — {d.max().date()}"


def cross_validate(name, params, X, y, dates, n_numeric, n_splits,
                   trial=None, collect_oof=False, verbose=True):
    """
    Расширяющееся окно: каждый следующий фолд обучается на большем прошлом и
    проверяется на более позднем периоде. Фолды без фрода в проверочной части
    пропускаются (PR-AUC не определён).

    Фолды TimeSeriesSplit состоят из непрерывных диапазонов строк, поэтому
    используются срезы (views) без копирования матрицы.
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores, folds, oof_y, oof_p = [], [], [], []

    for k, (tr, va) in enumerate(tscv.split(np.arange(len(y))), 1):
        tr_s, va_s = slice(tr[0], tr[-1] + 1), slice(va[0], va[-1] + 1)
        y_tr, y_va = y[tr_s], y[va_s]
        fraud_va = int(y_va.sum())
        info = {"fold": k, "n_train": len(y_tr), "fraud_train": int(y_tr.sum()),
                "n_val": len(y_va), "fraud_val": fraud_va,
                "val_prevalence_pct": round(fraud_va / len(y_va) * 100, 4)}
        if verbose:
            log(f"    фолд {k}: train {len(y_tr):,} (фрод {int(y_tr.sum()):,}, {_span(dates, tr_s)}) | "
                f"val {len(y_va):,} (фрод {fraud_va:,}, {info['val_prevalence_pct']:.3f}%, {_span(dates, va_s)})")
        if fraud_va == 0:
            info["pr_auc"] = None
            folds.append(info)
            if verbose:
                log("      нет фрода в val — фолд пропущен")
            continue

        model = make_model(name, params, y_tr, n_numeric)
        model.fit(X[tr_s], y_tr)
        prob = model.predict_proba(X[va_s])[:, 1]
        ap = float(average_precision_score(y_va, prob))
        scores.append(ap)
        info["pr_auc"] = round(ap, 4)
        folds.append(info)
        if collect_oof:
            oof_y.append(y_va)
            oof_p.append(prob.astype(np.float32))
        del model
        if verbose:
            log(f"      PR-AUC = {ap:.4f}")

        if trial is not None:
            trial.report(float(np.mean(scores)), step=k)
            if trial.should_prune():
                raise optuna.TrialPruned()

    result = {
        "mean": float(np.mean(scores)) if scores else 0.0,
        "std": float(np.std(scores)) if scores else 0.0,
        "folds": folds,
    }
    if collect_oof and oof_y:
        result["oof_y"] = np.concatenate(oof_y)
        result["oof_p"] = np.concatenate(oof_p)
    return result


# =============================================================================
# 4. ПОДБОР ГИПЕРПАРАМЕТРОВ
# =============================================================================

def run_hpo(name, key, X_sub, y_sub, dates_sub, n_numeric, spw_max, n_trials, db_path):
    """Optuna (TPE + MedianPruner), история в SQLite — прерванный подбор можно продолжить."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        study_name=f"exp1_{key}", direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
        storage=f"sqlite:///{db_path}", load_if_exists=True,
    )
    done = len([t for t in study.trials if t.state in (optuna.trial.TrialState.COMPLETE,
                                                       optuna.trial.TrialState.PRUNED)])
    remaining = max(n_trials - done, 0)
    log(f"\n  [HPO] {name}: подвыборка {len(y_sub):,} строк (фрод {int(y_sub.sum()):,}); "
        f"попыток всего {n_trials}, уже выполнено {done}, осталось {remaining}")

    def objective(trial):
        t0 = time.time()
        params = suggest_params(name, trial, spw_max)
        res = cross_validate(name, params, X_sub, y_sub, dates_sub, n_numeric, CV_FOLDS,
                             trial=trial, verbose=False)
        log(f"    попытка {trial.number:>3}: PR-AUC(cv)={res['mean']:.4f} ± {res['std']:.4f}  "
            f"[{time.time() - t0:.0f} с]  {params}")
        return res["mean"]

    if remaining:
        study.optimize(objective, n_trials=remaining, gc_after_trial=True)
    return study


# =============================================================================
# 5. ОЦЕНКА
# =============================================================================

def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    i = int(np.argmax(f1[:-1]))
    return float(thr[i]), float(f1[i])


def threshold_metrics(y, p, thr):
    pred = (p >= thr).astype(np.int8)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def finalize(name, variant, params, cv, data, n_numeric):
    """
    Порог — по out-of-fold предсказаниям; затем обучение на всём train и
    единственная оценка на test.
    """
    thr, f1_val = best_f1_threshold(cv["oof_y"], cv["oof_p"])
    log(f"  [{variant}] порог по out-of-fold предсказаниям: {thr:.4f} (F1 на валидации {f1_val:.4f})")

    t0 = time.time()
    model = make_model(name, params, data.y_train, n_numeric)
    model.fit(data.X_train, data.y_train)
    prob = model.predict_proba(data.X_test)[:, 1].astype(np.float32)
    log(f"  [{variant}] финальное обучение на всём train и оценка на test: {time.time() - t0:.0f} с")

    pr_auc = float(average_precision_score(data.y_test, prob))
    m05 = threshold_metrics(data.y_test, prob, DECISION_THRESHOLD)
    mth = threshold_metrics(data.y_test, prob, thr)
    log(f"  [{variant}] TEST PR-AUC = {pr_auc:.4f} | "
        f"порог 0,5: P={m05['precision']:.4f} R={m05['recall']:.4f} F1={m05['f1']:.4f} | "
        f"порог {thr:.3f}: P={mth['precision']:.4f} R={mth['recall']:.4f} F1={mth['f1']:.4f}")

    row = {
        "Model": name, "Variant": variant,
        "CV PR-AUC (mean)": round(cv["mean"], 4), "CV PR-AUC (std)": round(cv["std"], 4),
        "Test PR-AUC": round(pr_auc, 4),
        "P@0.5": round(m05["precision"], 4), "R@0.5": round(m05["recall"], 4), "F1@0.5": round(m05["f1"], 4),
        "Threshold (val)": round(thr, 4),
        "P@thr": round(mth["precision"], 4), "R@thr": round(mth["recall"], 4), "F1@thr": round(mth["f1"], 4),
        "TP@0.5": m05["tp"], "FP@0.5": m05["fp"], "FN@0.5": m05["fn"],
        "TP@thr": mth["tp"], "FP@thr": mth["fp"], "FN@thr": mth["fn"],
        "Params": json.dumps(params, ensure_ascii=False),
    }
    return row, prob


# =============================================================================
# 6. ПОЛНЫЙ ЦИКЛ ДЛЯ ОДНОЙ МОДЕЛИ
# =============================================================================

def run_model(key, data, X_sub, y_sub, dates_sub, n_trials, top_k, out_dir):
    name = MODEL_KEYS[key]
    n_num = data.n_numeric
    spw_max = float((data.y_train == 0).sum() / max((data.y_train == 1).sum(), 1))
    log("\n" + "=" * 72)
    log(f"  {name}")
    log("=" * 72)
    t_model = time.time()
    rows, probs, cv_folds = [], {}, []

    # --- A. Параметры по умолчанию ---
    log(f"\n  [A] Параметры по умолчанию: {DEFAULT_PARAMS[name]}")
    log("  Кросс-валидация на полном train:")
    cv_def = cross_validate(name, DEFAULT_PARAMS[name], data.X_train, data.y_train, data.dates_train,
                            n_num, CV_FOLDS, collect_oof=True)
    log(f"  CV PR-AUC = {cv_def['mean']:.4f} ± {cv_def['std']:.4f}")
    row, prob = finalize(name, "default", DEFAULT_PARAMS[name], cv_def, data, n_num)
    rows.append(row)
    probs[f"{key}_default"] = prob
    cv_folds += [{"Model": name, "Variant": "default", "Candidate": "default", **f} for f in cv_def["folds"]]

    # --- B. Подбор гиперпараметров ---
    study = run_hpo(name, key, X_sub, y_sub, dates_sub, n_num, spw_max, n_trials,
                    os.path.join(out_dir, "optuna_exp1.db"))
    study.trials_dataframe().to_csv(os.path.join(out_dir, f"exp1_optuna_trials_{key}.csv"), index=False)

    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    done.sort(key=lambda t: t.value, reverse=True)
    top = done[:top_k]
    log(f"\n  [B] Лучшие {len(top)} конфигураций по подвыборке перепроверяются на полном train:")

    best_cv, best_params, best_label = None, None, None
    for rank, t in enumerate(top, 1):
        label = f"trial {t.number}"
        log(f"\n  Кандидат {rank} ({label}): подвыборка PR-AUC = {t.value:.4f}, параметры: {t.params}")
        cv = cross_validate(name, t.params, data.X_train, data.y_train, data.dates_train,
                            n_num, CV_FOLDS, collect_oof=True)
        log(f"  CV PR-AUC на полном train = {cv['mean']:.4f} ± {cv['std']:.4f}")
        cv_folds += [{"Model": name, "Variant": "tuned", "Candidate": label, **f} for f in cv["folds"]]
        if best_cv is None or cv["mean"] > best_cv["mean"]:
            best_cv, best_params, best_label = cv, dict(t.params), label

    log(f"\n  Выбрана конфигурация {best_label} (CV PR-AUC = {best_cv['mean']:.4f}): {best_params}")
    row, prob = finalize(name, "tuned", best_params, best_cv, data, n_num)
    rows.append(row)
    probs[f"{key}_tuned"] = prob

    pd.DataFrame(cv_folds).to_csv(os.path.join(out_dir, f"exp1_cv_folds_{key}.csv"), index=False)
    log(f"\n  [{name}: {(time.time() - t_model) / 60:.1f} мин]")
    return rows, probs


# =============================================================================
# ТОЧКА ВХОДА
# =============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=list(MODEL_KEYS), default=list(MODEL_KEYS))
    parser.add_argument("--quick", action="store_true",
                        help="быстрая проверка: 2%% данных, 3 попытки, 3 фолда (результаты не для диплома)")
    args = parser.parse_args()

    global CV_FOLDS
    from config import RESULT_DIR
    out_dir = RESULT_DIR + ("/quick" if args.quick else "")
    os.makedirs(out_dir, exist_ok=True)
    warnings.filterwarnings("ignore", category=UserWarning)

    n_trials, top_k, frac = dict(N_TRIALS), TOP_K_FULL, HPO_SAMPLE_FRACTION
    if args.quick:
        CV_FOLDS, top_k, frac = 3, 1, 0.5
        n_trials = {k: 3 for k in n_trials}

    # --- Данные ---
    data = prepare_data(TEST_CUTOFF_YEAR, save_dir=out_dir)
    if args.quick:
        rng = np.random.default_rng(RANDOM_STATE)
        tr = np.sort(rng.choice(len(data.y_train), int(len(data.y_train) * 0.02), replace=False))
        te = np.sort(rng.choice(len(data.y_test), int(len(data.y_test) * 0.1), replace=False))
        data.X_train, data.y_train, data.dates_train = data.X_train[tr], data.y_train[tr], data.dates_train[tr]
        data.X_test, data.y_test, data.dates_test = data.X_test[te], data.y_test[te], data.dates_test[te]
        log(f"\n[QUICK] train {len(tr):,} строк, test {len(te):,} строк")

    # --- Подвыборка для поиска: равномерная, порядок по времени сохраняется ---
    rng = np.random.default_rng(RANDOM_STATE)
    mask = rng.random(len(data.y_train)) < frac
    X_sub, y_sub, dates_sub = data.X_train[mask], data.y_train[mask], data.dates_train[mask]
    log(f"\n[HPO] Подвыборка train: {len(y_sub):,} из {len(data.y_train):,} строк "
        f"(фрод {int(y_sub.sum()):,}, {y_sub.mean() * 100:.3f}%)")

    # --- Настройки запуска (для воспроизводимости) ---
    settings = {
        "random_state": RANDOM_STATE, "test_cutoff_year": TEST_CUTOFF_YEAR, "cv_folds": CV_FOLDS,
        "hpo_sample_fraction": frac, "top_k_full": top_k, "n_trials": n_trials,
        "xgb_device": XGB_DEVICE, "n_features": len(data.feature_names), "quick": args.quick,
        "default_params": DEFAULT_PARAMS,
    }
    with open(os.path.join(out_dir, "exp1_settings.json"), "w", encoding="utf-8") as f:
        json.dump(settings, f, ensure_ascii=False, indent=2)

    # --- Модели ---
    all_rows, all_probs = [], {}
    for key in args.models:
        rows, probs = run_model(key, data, X_sub, y_sub, dates_sub, n_trials[key], top_k, out_dir)
        all_rows += rows
        all_probs.update(probs)
        # Сохраняем после каждой модели: прерывание не теряет готовые результаты.
        # Результаты других моделей из предыдущих запусков (--models) сохраняются.
        res_path = os.path.join(out_dir, "exp1_results.csv")
        npz_path = os.path.join(out_dir, "exp1_test_probs.npz")
        new_df = pd.DataFrame(all_rows)
        if os.path.exists(res_path):
            old_df = pd.read_csv(res_path)
            new_df = pd.concat([old_df[~old_df["Model"].isin(new_df["Model"])], new_df], ignore_index=True)
        new_df.to_csv(res_path, index=False)
        merged_probs = {}
        if os.path.exists(npz_path):
            with np.load(npz_path) as z:
                merged_probs = {k: z[k] for k in z.files if k != "y_test"}
        merged_probs.update(all_probs)
        np.savez_compressed(npz_path, y_test=data.y_test, **merged_probs)

    # --- Сводная таблица ---
    summary = pd.read_csv(os.path.join(out_dir, "exp1_results.csv")).set_index(["Model", "Variant"])
    cols = ["CV PR-AUC (mean)", "Test PR-AUC", "P@0.5", "R@0.5", "F1@0.5", "Threshold (val)", "P@thr", "R@thr", "F1@thr"]
    log("\n" + "=" * 72)
    log("  СВОДНАЯ ТАБЛИЦА — ЭКСПЕРИМЕНТ 1 (без FE, без SMOTE)")
    log("=" * 72)
    log(summary[cols].to_string())
    log("=" * 72)
    log(f"\n[INFO] Результаты сохранены в {out_dir}")


if __name__ == "__main__":
    main()