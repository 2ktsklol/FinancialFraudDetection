"""
experiment_core.py
==================
Общая логика экспериментов дипломной работы (модель — XGBoost):
    эксп. 1 — без FE, без SMOTE;  эксп. 2 — FE;  эксп. 3 — SMOTE;  эксп. 4 — FE + SMOTE.
Все эксперименты идут по одной схеме; отличаются только шагами пайплайна
(ExperimentConfig.pre_steps — инженерия признаков, ExperimentConfig.sampler — балансировка).

СХЕМА
-----
Данные: общий датасет стандартной предобработки (default_preprocess_data.py, версия v3):
train — 2010–2017 без месяцев без фрода (57 месяцев), test — 01.2018–10.2019 (22 месяца).

1. Валидация — скользящее окно по месяцам train (все они содержат фрод):
   обучение на WINDOW_TRAIN месяцах -> проверка на следующих WINDOW_VAL месяцах ->
   сдвиг на WINDOW_STEP месяцев. При 12 / 3 / 3 и 57 месяцах — 15 фолдов.
   Проверочные окна не пересекаются: каждый месяц с 13-го по 57-й проверяется один раз.
   Пайплайн (FE -> кодирование -> [SMOTE] -> XGBoost) обучается заново в каждом фолде
   только на его обучающем окне.
2. Подбор гиперпараметров — Optuna (TPE + MedianPruner) по всем фолдам; целевая
   метрика — средний PR-AUC по фолдам. История хранится в SQLite (подбор можно
   прервать и продолжить).
3. Порог классификации — максимум F1 на out-of-fold предсказаниях всех проверочных
   окон (без обращения к test).
4. Финальное обучение — основной вариант: подобранные параметры (tuned) + весь
   очищенный train (full). Дополнительно (если не задан main_only) — параметры по
   умолчанию (default) и обучение на последнем окне:
       window — последнее окно train (WINDOW_TRAIN последних месяцев), как в валидации;
       full   — весь очищенный train.
   Каждая из 4 моделей один раз оценивается на test.
5. Оценка на test: PR-AUC (основная), ROC-AUC, 95% бутстреп-интервал PR-AUC,
   Precision / Recall / F1 при пороге 0,5 и при пороге из п. 3, PR-AUC по каждому
   месяцу test (устойчивость во времени), доля найденного фрода по merchant_state
   (какие паттерны модель ловит), время обучения, задержка предсказания
   (пакетная и для одиночной транзакции), важность признаков.
"""

from __future__ import annotations

import json
import os
import time
import warnings
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

try:
    import optuna
except ImportError as exc:
    raise SystemExit("Не установлен optuna: выполните  pip install optuna") from exc

from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from default_preprocess_data import (
    DATASET_VERSION, PreparedData, _default_dataset_dir, dataset_exists, load_prepared_data, prepare_data,
)
from model_encoders import FEATURE_BLOCKS, XGBEncoder


# =============================================================================
# 1. НАСТРОЙКИ
# =============================================================================

@dataclass
class RunSettings:
    random_state: int = 42
    test_cutoff_year: int = 2018
    window_train: int = 12           # месяцев в обучающем окне
    window_val: int = 3              # месяцев в проверочном окне
    window_step: int = 3             # сдвиг окна, месяцев
    n_trials: int = 30               # попыток Optuna — одинаковый бюджет во всех экспериментах
    pruner_startup: int = 5          # первые попытки не прерываются
    pruner_warmup: int = 4           # фолдов до первой возможной остановки попытки
    final_train: tuple = ("window", "full")
    xgb_device: str = "cpu"          # "cuda" — только для видеокарт NVIDIA
    n_jobs: int = -1                 # потоков XGBoost при обучении
    decision_threshold: float = 0.5
    bootstrap_n: int = 1000          # повторов бутстрепа для доверительного интервала PR-AUC
    latency_single_n: int = 300      # одиночных транзакций для замера задержки
    shap: bool = True                # SHAP для основного варианта (tuned + full) на train и test
    shap_legit_sample: int = 50_000  # легитимных операций в выборке для SHAP (весь фрод берётся целиком)
    save_model: bool = True          # сохранять итоговую модель основного варианта (joblib)
    quick: bool = False              # быстрая проверка (результаты не для диплома)
    # Только основной вариант: подобранная конфигурация (tuned) + обучение на всём train (full).
    # Исходная конфигурация при этом оценивается на валидации как попытка 0 Optuna.
    main_only: bool = False


# Гиперпараметры XGBoost по умолчанию (точка сравнения «до подбора»)
DEFAULT_PARAMS = {
    "n_estimators": 100, "max_depth": 6, "learning_rate": 0.1,
    "scale_pos_weight": "auto",                 # auto = n_legit / n_fraud обучающей части
    "max_cat_to_onehot": 4, "max_cat_threshold": 64,
}


@dataclass
class ExperimentConfig:
    name: str                                    # "exp1" — префикс файлов результатов
    title: str                                   # для логов и сводной таблицы
    # Шаги пайплайна ДО кодирования (инженерия признаков): params -> [(имя, трансформер), ...]
    pre_steps: Callable[[dict], list] | None = None
    # Шаг балансировки ПОСЛЕ кодирования (SMOTE): params -> (имя, сэмплер); пайплайн imblearn
    sampler: Callable[[dict], tuple] | None = None
    # Дополнительные гиперпараметры для подбора (например, параметры SMOTE): trial -> dict
    suggest_extra: Callable[["optuna.Trial"], dict] | None = None
    default_extra: dict = field(default_factory=dict)
    # Загрузчик данных (s, dataset_dir, rebuild) -> PreparedData; None — общий датасет (эксп. 1)
    data_loader: Callable | None = None
    # Эксперимент для парного сравнения основного варианта (tuned + full), например "exp1"
    compare_to: str | None = None
    # Гиперпараметры, которые не подбираются и одинаковы во всех попытках
    # (эксп. 3–4: {"scale_pos_weight": 1.0} — дисбаланс компенсирует только SMOTE)
    fixed_params: dict = field(default_factory=dict)
    # Метка варианта в имени study Optuna (эксп. 3–4: метод и пропорция SMOTE), чтобы попытки
    # разных вариантов не смешивались в одной базе
    study_tag: str = ""


def log(msg: str = "") -> None:
    print(msg, flush=True)


# =============================================================================
# 2. ДАННЫЕ
# =============================================================================

def load_data(s: RunSettings, dataset_dir: Path | None = None, rebuild: bool = False,
              loader: Callable | None = None) -> PreparedData:
    """Читает датасет эксперимента (по умолчанию — общий); если его нет (или rebuild) — создаёт."""
    if loader is not None:
        data = loader(s, dataset_dir, rebuild)
        d = Path(getattr(data, "dataset_dir", "") or "")
    else:
        d = Path(dataset_dir) if dataset_dir else _default_dataset_dir()
        if rebuild or not dataset_exists(d):
            log(f"[INFO] Выполняется стандартная предобработка, датасет будет сохранён в {d}")
            data = prepare_data(s.test_cutoff_year, dataset_dir=str(d))
        else:
            data = load_prepared_data(str(d))
    tr_max, te_min = pd.Timestamp(data.dates_train.max()), pd.Timestamp(data.dates_test.min())
    if tr_max.year >= s.test_cutoff_year or te_min.year < s.test_cutoff_year:
        raise SystemExit(f"Граница train/test в датасете ({tr_max.date()} / {te_min.date()}) не совпадает "
                         f"с test_cutoff_year={s.test_cutoff_year}: запустите с --rebuild")
    if not np.all(np.diff(data.dates_train.astype("datetime64[ns]").astype(np.int64)) >= 0):
        raise SystemExit("Строки train не упорядочены по времени")
    data.dataset_dir = str(d)
    return data


def subsample_quick(data: PreparedData, s: RunSettings, train_frac=0.10, test_frac=0.20) -> None:
    """Быстрая проверка: случайная доля строк (порядок по времени сохраняется)."""
    rng = np.random.default_rng(s.random_state)
    for part, frac in (("train", train_frac), ("test", test_frac)):
        y = getattr(data, f"y_{part}")
        idx = np.flatnonzero(rng.random(len(y)) < frac)
        setattr(data, f"{part}_df", getattr(data, f"{part}_df").iloc[idx].reset_index(drop=True))
        setattr(data, f"y_{part}", y[idx])
        setattr(data, f"dates_{part}", getattr(data, f"dates_{part}")[idx])


# =============================================================================
# 3. СКОЛЬЗЯЩИЕ ОКНА ПО МЕСЯЦАМ
# =============================================================================

@dataclass
class Window:
    fold: int
    train_from: str
    train_to: str
    val_from: str
    val_to: str
    tr: slice
    va: slice


def _month_bounds(dates: np.ndarray):
    """Месяцы (по порядку) и границы строк каждого месяца (строки упорядочены по времени)."""
    per = pd.DatetimeIndex(dates).to_period("M")
    codes = per.year.to_numpy() * 12 + per.month.to_numpy()
    starts = np.r_[0, np.flatnonzero(np.diff(codes)) + 1]
    bounds = np.r_[starts, len(codes)]
    months = [str(per[i]) for i in starts]
    return months, bounds


def make_windows(dates: np.ndarray, n_train: int, n_val: int, step: int) -> list[Window]:
    months, b = _month_bounds(dates)
    M = len(months)
    if M < n_train + n_val:
        raise ValueError(f"Месяцев в train {M} меньше, чем окно {n_train} + {n_val}")
    wins = []
    for k, s in enumerate(range(0, M - n_train - n_val + 1, step), 1):
        t0, t1, v1 = s, s + n_train, s + n_train + n_val
        wins.append(Window(k, months[t0], months[t1 - 1], months[t1], months[v1 - 1],
                           slice(b[t0], b[t1]), slice(b[t1], b[v1])))
    return wins


def last_window(dates: np.ndarray, n_train: int) -> tuple[slice, str, str]:
    months, b = _month_bounds(dates)
    M = len(months)
    k = max(M - n_train, 0)
    return slice(b[k], b[M]), months[k], months[M - 1]


def windows_table(wins: list[Window], y: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame([{
        "fold": w.fold, "train_from": w.train_from, "train_to": w.train_to,
        "val_from": w.val_from, "val_to": w.val_to,
        "n_train": w.tr.stop - w.tr.start, "fraud_train": int(y[w.tr].sum()),
        "n_val": w.va.stop - w.va.start, "fraud_val": int(y[w.va].sum()),
        "val_prevalence_pct": round(float(y[w.va].mean()) * 100, 4),
    } for w in wins])


# =============================================================================
# 4. МОДЕЛЬ
# =============================================================================

def make_classifier(params: dict, y_fit: np.ndarray, s: RunSettings) -> XGBClassifier:
    p = dict(params)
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
        # Native Categorical Handling: признаки типа category
        enable_categorical=True,
        max_cat_to_onehot=int(p.get("max_cat_to_onehot", 4)),
        max_cat_threshold=int(p.get("max_cat_threshold", 64)),
        tree_method="hist", eval_metric="aucpr",
        random_state=s.random_state, n_jobs=s.n_jobs, verbosity=0,
    )
    if s.xgb_device != "cpu":
        kwargs["device"] = s.xgb_device
    return XGBClassifier(**kwargs)


def make_pipeline(cfg: ExperimentConfig, params: dict, y_fit: np.ndarray, s: RunSettings):
    """[FE] -> кодирование (category) -> [SMOTE] -> XGBoost. Обучается заново в каждом фолде."""
    steps = list(cfg.pre_steps(params)) if cfg.pre_steps else []
    steps.append(("enc", XGBEncoder()))
    if cfg.sampler:
        steps.append(cfg.sampler(params))
    steps.append(("clf", make_classifier(params, y_fit, s)))
    if cfg.sampler:
        from imblearn.pipeline import Pipeline as ImbPipeline   # сэмплер работает только при fit
        return ImbPipeline(steps)
    return Pipeline(steps)


def suggest_params(cfg: ExperimentConfig, trial: "optuna.Trial", spw_max: float) -> dict:
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 50.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
    }
    # Порядок запросов к Optuna сохранён как в эксп. 1–2 (воспроизводимость TPE при том же seed)
    if "scale_pos_weight" not in cfg.fixed_params:
        params["scale_pos_weight"] = trial.suggest_float("scale_pos_weight", 1.0, spw_max, log=True)
    # Максимум категорий в одной ветви разбиения (влияет на mcc, 109 кодов)
    params["max_cat_threshold"] = trial.suggest_int("max_cat_threshold", 4, 64, log=True)
    if cfg.suggest_extra:
        params.update(cfg.suggest_extra(trial))
    params.update(cfg.fixed_params)
    return params


# =============================================================================
# 5. КРОСС-ВАЛИДАЦИЯ ПО ОКНАМ
# =============================================================================

def cross_validate(cfg, params, X, y, wins, s, trial=None, collect_oof=False, verbose=True):
    scores, folds, oof_y, oof_p, oof_f = [], [], [], [], []
    for w in wins:
        y_tr, y_va = y[w.tr], y[w.va]
        info = {"fold": w.fold, "train_period": f"{w.train_from} — {w.train_to}",
                "val_period": f"{w.val_from} — {w.val_to}",
                "n_train": len(y_tr), "fraud_train": int(y_tr.sum()),
                "n_val": len(y_va), "fraud_val": int(y_va.sum())}
        if y_va.sum() == 0 or y_tr.sum() == 0:
            info["pr_auc"] = None
            folds.append(info)
            if verbose:
                log(f"    фолд {w.fold:>2}: нет фрода в обучающей или проверочной части — пропущен")
            continue
        t0 = time.time()
        model = make_pipeline(cfg, params, y_tr, s)
        model.fit(X.iloc[w.tr], y_tr)
        prob = model.predict_proba(X.iloc[w.va])[:, 1]
        ap = float(average_precision_score(y_va, prob))
        scores.append(ap)
        info["pr_auc"] = round(ap, 4)
        info["seconds"] = round(time.time() - t0, 1)
        folds.append(info)
        if collect_oof:
            oof_y.append(y_va)
            oof_p.append(prob.astype(np.float32))
            oof_f.append(np.full(len(y_va), w.fold, dtype=np.int16))
        del model
        if verbose:
            log(f"    фолд {w.fold:>2}: train {info['train_period']} ({len(y_tr):,}; фрод {info['fraud_train']:,}) | "
                f"val {info['val_period']} ({len(y_va):,}; фрод {info['fraud_val']:,}) | "
                f"PR-AUC {ap:.4f} [{info['seconds']:.0f} с]")
        if trial is not None:
            trial.report(float(np.mean(scores)), step=w.fold)
            if trial.should_prune():
                raise optuna.TrialPruned()
    res = {"mean": float(np.mean(scores)) if scores else 0.0,
           "std": float(np.std(scores)) if scores else 0.0,
           "min": float(np.min(scores)) if scores else 0.0,
           "max": float(np.max(scores)) if scores else 0.0,
           "folds": folds}
    if collect_oof and oof_y:
        res["oof_y"] = np.concatenate(oof_y)
        res["oof_p"] = np.concatenate(oof_p)
        res["oof_fold"] = np.concatenate(oof_f)
    return res


# =============================================================================
# 6. ПОДБОР ГИПЕРПАРАМЕТРОВ
# =============================================================================

def run_hpo(cfg, X, y, wins, s, out_dir, spw_max):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study_name = f"{cfg.name}_{DATASET_VERSION}_xgb_w{s.window_train}-{s.window_val}-{s.window_step}" \
        + (f"_{cfg.study_tag}" if cfg.study_tag else "")
    sampler = optuna.samplers.TPESampler(seed=s.random_state)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=s.pruner_startup, n_warmup_steps=s.pruner_warmup)
    db = Path(out_dir) / f"optuna_{cfg.name}.db"
    try:
        study = optuna.create_study(study_name=study_name, direction="maximize", sampler=sampler,
                                    pruner=pruner, storage=f"sqlite:///{db.as_posix()}", load_if_exists=True)
    except Exception as e:  # например, нет прав на запись — подбор без сохранения истории
        log(f"  [ВНИМАНИЕ] SQLite-хранилище Optuna недоступно ({e}); история не сохраняется")
        study = optuna.create_study(study_name=study_name, direction="maximize", sampler=sampler, pruner=pruner)
    states = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    if not study.trials:
        # Первая попытка — параметры по умолчанию (scale_pos_weight = n_legit / n_fraud train):
        # подобранная конфигурация по CV не может оказаться хуже исходной точки.
        start = {k: v for k, v in DEFAULT_PARAMS.items() if k != "max_cat_to_onehot"}
        start.update({"scale_pos_weight": spw_max, "subsample": 1.0, "colsample_bytree": 1.0,
                      "min_child_weight": 1.0, "reg_lambda": 1.0, "gamma": 0.0})
        if cfg.default_extra:
            start.update(cfg.default_extra)
        for k in cfg.fixed_params:          # фиксированные параметры не входят в пространство поиска
            start.pop(k, None)
        study.enqueue_trial(start)
        log("  Попытка 0 — параметры по умолчанию (точка отсчёта для подбора)")
    done = len([t for t in study.trials if t.state in states])
    remaining = max(s.n_trials - done, 0)
    if done > s.n_trials:
        log(f"  [ВНИМАНИЕ] в базе уже {done} попыток — больше заданных {s.n_trials}; лучшая конфигурация "
            f"выбирается из всех {done}. Для одинакового бюджета во всех экспериментах используйте --trials 30")
    log(f"\n  [HPO] study {study_name}: попыток всего {s.n_trials}, уже выполнено {done}, осталось {remaining}")

    def objective(trial):
        t0 = time.time()
        params = suggest_params(cfg, trial, spw_max)
        res = cross_validate(cfg, params, X, y, wins, s, trial=trial, verbose=False)
        trial.set_user_attr("std", res["std"])
        trial.set_user_attr("seconds", round(time.time() - t0, 1))
        log(f"    попытка {trial.number:>3}: PR-AUC(cv) = {res['mean']:.4f} ± {res['std']:.4f} "
            f"[{time.time() - t0:.0f} с]  {_short(params)}")
        return res["mean"]

    def on_pruned(study, trial):
        if trial.state == optuna.trial.TrialState.PRUNED:
            log(f"    попытка {trial.number:>3}: остановлена pruner'ом после фолда "
                f"{trial.last_step} (PR-AUC {trial.intermediate_values.get(trial.last_step, float('nan')):.4f})")

    if remaining:
        study.optimize(objective, n_trials=remaining, gc_after_trial=True, callbacks=[on_pruned])
    return study


def _short(params: dict) -> str:
    return "{" + ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in params.items()) + "}"


# =============================================================================
# 7. ОЦЕНКА НА TEST
# =============================================================================

def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    i = int(np.argmax(f1[:-1]))
    return float(thr[i]), float(f1[i])


def threshold_metrics(y, p, thr):
    pred = p >= thr
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def fold_metrics(cv: dict, s: RunSettings) -> tuple[pd.DataFrame, float]:
    """
    Precision / Recall / F1 на проверочных окнах: по каждому фолду и по объединённым
    out-of-fold предсказаниям всех окон — при пороге 0,5 и при пороге, выбранном
    по максимуму F1 на тех же OOF-предсказаниях (поэтому при этом пороге метрики
    валидации несколько оптимистичны). Возвращает (таблица, порог).
    """
    thr, _ = best_f1_threshold(cv["oof_y"], cv["oof_p"])
    info = {f["fold"]: f for f in cv["folds"]}
    rows = []

    def one(label, y, p, extra):
        r = {"fold": label, **extra, "n_val": len(y), "fraud_val": int(y.sum()),
             "pr_auc": round(float(average_precision_score(y, p)), 4) if y.sum() else np.nan}
        for tag, t in (("0.5", s.decision_threshold), ("thr", thr)):
            m = threshold_metrics(y, p, t)
            r.update({f"precision@{tag}": round(m["precision"], 4), f"recall@{tag}": round(m["recall"], 4),
                      f"f1@{tag}": round(m["f1"], 4), f"tp@{tag}": m["tp"], f"fp@{tag}": m["fp"],
                      f"fn@{tag}": m["fn"]})
        return r

    for k in np.unique(cv["oof_fold"]):
        idx = cv["oof_fold"] == k
        f = info.get(int(k), {})
        rows.append(one(int(k), cv["oof_y"][idx], cv["oof_p"][idx],
                        {"val_period": f.get("val_period", "")}))
    per_fold = pd.DataFrame(rows)
    metric_cols = [c for c in per_fold.columns if c.startswith(("pr_auc", "precision@", "recall@", "f1@"))]
    mean = {"fold": "mean", **{c: round(float(per_fold[c].mean()), 4) for c in metric_cols}}
    std = {"fold": "std", **{c: round(float(per_fold[c].std(ddof=0)), 4) for c in metric_cols}}
    oof = one("OOF (все окна)", cv["oof_y"], cv["oof_p"], {"val_period": "все проверочные окна"})
    table = pd.concat([per_fold, pd.DataFrame([mean, std, oof])], ignore_index=True)
    for c in ["n_val", "fraud_val"] + [c for c in table.columns if c.startswith(("tp@", "fp@", "fn@"))]:
        table[c] = table[c].astype("Int64")
    table.insert(1, "threshold", round(thr, 4))
    return table, thr


def log_fold_metrics(variant: str, table: pd.DataFrame) -> None:
    log(f"\n  [{variant}] метрики на проверочных окнах (порог из OOF = {table['threshold'].iloc[0]:.3f}):")
    log("    фолд   PR-AUC  |  P@0.5   R@0.5  F1@0.5 |  P@thr   R@thr  F1@thr")
    for _, r in table.iterrows():
        log(f"    {str(r['fold']):<6} {r['pr_auc']:.4f}  | {r['precision@0.5']:.4f}  {r['recall@0.5']:.4f}  "
            f"{r['f1@0.5']:.4f} | {r['precision@thr']:.4f}  {r['recall@thr']:.4f}  {r['f1@thr']:.4f}")


def thesis_fold_table(tables: dict) -> pd.DataFrame:
    """Таблица для текста работы: PR-AUC исходной и подобранной конфигураций по фолдам
    + Precision / Recall / F1 подобранной конфигурации при пороге из OOF и при 0,5."""
    t = tables["tuned"]
    cols = {
        "Фолд": t["fold"],
        "Период валидации": t.get("val_period", ""),
        "Фрод в валидации": t["fraud_val"].astype("Int64"),
    }
    if "default" in tables:
        cols["PR-AUC (исходная)"] = tables["default"]["pr_auc"].to_numpy()
    cols.update({
        "PR-AUC (подобранная)": t["pr_auc"],
        "Precision (порог OOF)": t["precision@thr"],
        "Recall (порог OOF)": t["recall@thr"],
        "F1 (порог OOF)": t["f1@thr"],
        "Precision (0,5)": t["precision@0.5"],
        "Recall (0,5)": t["recall@0.5"],
        "F1 (0,5)": t["f1@0.5"],
    })
    return pd.DataFrame(cols)


class FastAP:
    """
    Average Precision (= PR-AUC в sklearn) для взвешенных выборок за O(n):
    сортировка выполняется один раз, бутстреп задаётся весами Пуассона(1)
    (стандартная аппроксимация бутстрепа для больших выборок).
    """

    def __init__(self, y: np.ndarray, p: np.ndarray):
        self.order = np.argsort(-p, kind="mergesort")
        ps = p[self.order]
        self.ys = y[self.order].astype(np.float64)
        self.starts = np.r_[0, np.flatnonzero(np.diff(ps)) + 1]   # группы одинаковых значений p

    def score(self, w: np.ndarray | None = None) -> float:
        if w is None:
            wy, wt = self.ys, np.ones_like(self.ys)
        else:
            wt = w[self.order].astype(np.float64)
            wy = wt * self.ys
        tp = np.cumsum(np.add.reduceat(wy, self.starts))
        n = np.cumsum(np.add.reduceat(wt, self.starts))
        if tp[-1] == 0:
            return float("nan")
        # n = 0 возможно только в начале (все веса группы нулевые); там tp = 0 и вклад нулевой
        prec = np.divide(tp, n, out=np.zeros_like(tp), where=n > 0)
        rec = tp / tp[-1]
        return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))

    def bootstrap(self, n_boot: int, seed: int) -> tuple[float, float]:
        rng = np.random.default_rng(seed)
        vals = [self.score(rng.poisson(1.0, len(self.ys)).astype(np.float32)) for _ in range(n_boot)]
        lo, hi = np.nanpercentile(vals, [2.5, 97.5])
        return float(lo), float(hi)


def monthly_pr_auc(y, p, dates) -> pd.DataFrame:
    months = pd.DatetimeIndex(dates).to_period("M")
    rows = []
    for m in months.unique():
        idx = np.asarray(months == m)
        yy = y[idx]
        rows.append({"month": str(m), "n": int(idx.sum()), "fraud": int(yy.sum()),
                     "prevalence_pct": round(float(yy.mean()) * 100, 4),
                     "pr_auc": float(average_precision_score(yy, p[idx])) if yy.sum() else np.nan})
    return pd.DataFrame(rows)


def by_group_recall(y, p, groups: pd.Series, thr: float, s: RunSettings, top: int = 10) -> pd.DataFrame:
    """
    Фрод test в разрезе группы (merchant_state; пропуск = онлайн): сколько фрода,
    сколько найдено при пороге 0,5 и при пороге из валидации, средняя вероятность.
    Показывает, какие паттерны мошенничества модель ловит, а какие нет.
    """
    g = groups.astype("object").where(groups.notna(), "ONLINE").to_numpy()
    df = pd.DataFrame({"group": g, "y": y, "p": p})
    rows = []
    for name, d in df.groupby("group", sort=False):
        nf = int(d["y"].sum())
        if nf == 0:
            continue
        f = d[d["y"] == 1]
        rows.append({"merchant_state": name, "n": len(d), "fraud": nf,
                     "recall@0.5": round(float((f["p"] >= s.decision_threshold).mean()), 4),
                     "recall@thr": round(float((f["p"] >= thr).mean()), 4),
                     "alerts@thr": int((d["p"] >= thr).sum()),
                     "mean_p_fraud": round(float(f["p"].mean()), 4),
                     "mean_p_legit": round(float(d.loc[d["y"] == 0, "p"].mean()), 6) if nf < len(d) else np.nan})
    out = pd.DataFrame(rows).sort_values("fraud", ascending=False).reset_index(drop=True)
    return out.head(top) if top else out


def single_latency(model, X: pd.DataFrame, n: int, seed: int) -> dict:
    """Задержка оценки одной транзакции (вместе с подготовкой признаков), модель в 1 поток."""
    clf = model.named_steps["clf"]
    n_jobs = clf.get_params().get("n_jobs")
    clf.set_params(n_jobs=1)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(n, len(X)), replace=False)
    model.predict_proba(X.iloc[[idx[0]]])          # прогрев
    times = []
    for i in idx:
        row = X.iloc[[i]]
        t0 = time.perf_counter()
        model.predict_proba(row)
        times.append(time.perf_counter() - t0)
    clf.set_params(n_jobs=n_jobs)
    t = np.array(times) * 1000.0
    return {"p50_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95))}


def feature_importance(model) -> pd.DataFrame:
    clf = model.named_steps["clf"]
    booster = clf.get_booster()
    names = list(booster.feature_names or model.named_steps["enc"].get_feature_names_out())
    df = pd.DataFrame({"feature": names})
    for kind in ("total_gain", "gain", "weight"):
        sc = booster.get_score(importance_type=kind)
        df[kind] = [float(sc.get(n, 0.0)) for n in names]
    tot = df["total_gain"].sum()
    df["total_gain_share"] = df["total_gain"] / tot if tot > 0 else 0.0
    df = df.sort_values("total_gain", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return df



# =============================================================================
# 7a. SHAP (TreeSHAP, встроенный в XGBoost)
# =============================================================================

def _clf_input(model, X: pd.DataFrame) -> pd.DataFrame:
    """Вход классификатора: все шаги пайплайна, кроме модели; сэмплер (SMOTE) пропускается —
    интерпретируются только реальные операции."""
    for _, step in model.steps[:-1]:
        if hasattr(step, "fit_resample"):
            continue
        X = step.transform(X)
    return X


def shap_values(model, X: pd.DataFrame):
    """
    SHAP-значения XGBoost (точный TreeSHAP, pred_contribs=True), в единицах лог-шансов.
    Сумма значений по признакам + базовое значение = логит предсказанной вероятности.
    """
    import xgboost as xgb
    Xe = _clf_input(model, X)
    booster = model.named_steps["clf"].get_booster()
    contrib = booster.predict(xgb.DMatrix(Xe, enable_categorical=True), pred_contribs=True)
    sv = pd.DataFrame(np.asarray(contrib)[:, :-1], columns=list(Xe.columns), index=X.index)
    return Xe, sv, np.asarray(contrib)[:, -1]


def _shap_sample(y: np.ndarray, n_legit: int, seed: int) -> np.ndarray:
    """Весь фрод + случайная выборка легитимных операций (позиции строк, по возрастанию)."""
    rng = np.random.default_rng(seed)
    fraud = np.flatnonzero(y == 1)
    legit = np.flatnonzero(y == 0)
    legit = rng.choice(legit, size=min(n_legit, len(legit)), replace=False)
    return np.sort(np.concatenate([fraud, legit]))


def _shap_part_summary(sv: pd.DataFrame, y: np.ndarray, prevalence: float) -> pd.DataFrame:
    fr = y == 1
    a = sv.abs()
    df = pd.DataFrame({
        "mean_abs_shap_fraud": a[fr].mean(), "mean_abs_shap_legit": a[~fr].mean(),
        "mean_shap_fraud": sv[fr].mean(), "mean_shap_legit": sv[~fr].mean(),
    })
    # Среднее по всем операциям с учётом реальной доли фрода (выборка стратифицирована)
    df["mean_abs_shap_all"] = prevalence * df["mean_abs_shap_fraud"] + (1 - prevalence) * df["mean_abs_shap_legit"]
    for c in ("mean_abs_shap_all", "mean_abs_shap_fraud"):
        tot = df[c].sum()
        df[c.replace("mean_abs_shap", "share")] = df[c] / tot if tot > 0 else 0.0
    return df


def _shap_by_category(Xe: pd.DataFrame, sv: pd.DataFrame, y: np.ndarray, min_n: int = 20) -> pd.DataFrame:
    """Средний SHAP по значениям категориальных признаков: какие значения повышают / понижают риск."""
    rows = []
    for c in Xe.columns:
        if not isinstance(Xe[c].dtype, pd.CategoricalDtype):
            continue
        d = pd.DataFrame({"value": Xe[c].astype("object").where(Xe[c].notna(), "(пропуск)").to_numpy(),
                          "shap": sv[c].to_numpy(), "y": y})
        g = d.groupby("value").agg(n=("shap", "size"), fraud=("y", "sum"), mean_shap=("shap", "mean"))
        g = g[g["n"] >= min_n].reset_index()
        g.insert(0, "feature", c)
        rows.append(g)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    out["mean_shap"] = out["mean_shap"].round(4)
    return out.sort_values(["feature", "mean_shap"], ascending=[True, False]).reset_index(drop=True)


def _shap_examples(X: pd.DataFrame, sv: pd.DataFrame, base: np.ndarray, y: np.ndarray, p: np.ndarray,
                   thr: float, n_each: int = 3, top: int = 5) -> pd.DataFrame:
    """Локальные объяснения: верно найденный фрод, пропущенный фрод, ложные срабатывания."""
    pos = np.arange(len(y))
    kinds = [
        ("найденный фрод (TP)", pos[(y == 1) & (p >= thr)], -p),
        ("пропущенный фрод (FN)", pos[(y == 1) & (p < thr)], p),
        ("ложное срабатывание (FP)", pos[(y == 0) & (p >= thr)], -p),
    ]
    rows = []
    for kind, cand, key in kinds:
        if len(cand) == 0:
            continue
        chosen = cand[np.argsort(key[cand], kind="mergesort")[:n_each]]
        for k, i in enumerate(chosen, 1):
            contrib = sv.iloc[i]
            order = contrib.abs().sort_values(ascending=False).index[:top]
            for r, f in enumerate(order, 1):
                val = X.iloc[i][f] if f in X.columns else ""
                if pd.isna(val):
                    val = "(пропуск)"
                rows.append({"type": kind, "example": k, "probability": round(float(p[i]), 4),
                             "base_value": round(float(base[i]), 4), "rank": r, "feature": f,
                             "value": val, "shap": round(float(contrib[f]), 4)})
    return pd.DataFrame(rows)


def _save_figure(fig, path) -> None:
    """Сохраняет рисунок; ошибка записи (например, файл открыт в другой программе) не прерывает эксперимент."""
    import matplotlib.pyplot as plt
    try:
        fig.savefig(path, dpi=300)
    except OSError as e:
        log(f"  [ВНИМАНИЕ] рисунок не сохранён ({Path(path).name}): {e}. "
            f"Возможно, файл открыт в другой программе — закройте его; остальные результаты сохранены")
    finally:
        plt.close(fig)


def plot_shap(table: pd.DataFrame, out_path: Path, top: int = 12) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    t = table.copy()
    t["key"] = t[["train_mean_abs_shap_fraud", "test_mean_abs_shap_fraud"]].max(axis=1)
    t = t.sort_values("key", ascending=False).head(top)[::-1]
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(t) + 1.4))
    ax.barh(y + 0.2, t["train_mean_abs_shap_fraud"], height=0.38, color="#257de0", label="train")
    ax.barh(y - 0.2, t["test_mean_abs_shap_fraud"], height=0.38, color="#f47230", label="test")
    ax.set_yticks(y)
    ax.set_yticklabels(t.index)
    ax.set_xlabel("Средний |SHAP| по мошенническим операциям, лог-шансы")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="x", color="#e7e7e7")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ",")))
    fig.tight_layout()
    _save_figure(fig, out_path)


def shap_analysis(model, data, prob_test: np.ndarray, thr: float, s: RunSettings, out_dir, prefix: str) -> None:
    """
    SHAP на выборках из train и test (весь фрод + s.shap_legit_sample легитимных операций).
    Файлы: <prefix>_shap_importance.csv (train и test рядом), <prefix>_shap_by_category.csv,
    <prefix>_shap_examples_test.csv, <prefix>_shap_importance.png.
    """
    t0 = time.time()
    parts, cats = {}, []
    for part in ("train", "test"):
        X, y = getattr(data, f"{part}_df"), getattr(data, f"y_{part}")
        idx = _shap_sample(y, s.shap_legit_sample, s.random_state)
        Xs, ys = X.iloc[idx], y[idx]
        Xe, sv, base = shap_values(model, Xs)
        parts[part] = _shap_part_summary(sv, ys, float(y.mean()))
        cat = _shap_by_category(Xe, sv, ys)
        if len(cat):
            cat.insert(0, "part", part)
            cats.append(cat)
        if part == "test":
            # Проверка: сумма SHAP + базовое значение должна давать логит предсказанной вероятности
            p_shap = 1.0 / (1.0 + np.exp(-(sv.to_numpy().sum(axis=1) + base)))
            err = float(np.max(np.abs(p_shap - prob_test[idx])))
            log(f"    SHAP: проверка аддитивности на test — макс. отклонение вероятности {err:.2e}")
            ex = _shap_examples(Xs, sv, base, ys, prob_test[idx], thr)
            ex.to_csv(Path(out_dir) / f"{prefix}_shap_examples_test.csv", index=False, encoding="utf-8-sig")
        log(f"    SHAP {part}: {len(ys):,} операций (фрод {int(ys.sum()):,}, легитимных {int((ys == 0).sum()):,})")
    table = parts["train"].add_prefix("train_").join(parts["test"].add_prefix("test_"))
    table = table.sort_values("train_mean_abs_shap_all", ascending=False)
    table.insert(0, "rank_train", np.arange(1, len(table) + 1))
    table.insert(1, "rank_test", table["test_mean_abs_shap_all"].rank(ascending=False, method="min").astype(int))
    table.index.name = "feature"
    table.insert(2, "block", [FEATURE_BLOCKS.get(f, "") for f in table.index])
    table.round(5).to_csv(Path(out_dir) / f"{prefix}_shap_importance.csv", encoding="utf-8-sig")
    share_cols = ["train_share_all", "train_share_fraud", "test_share_all", "test_share_fraud"]
    blocks = table.groupby("block")[share_cols].sum().sort_values("train_share_all", ascending=False)
    blocks.round(4).to_csv(Path(out_dir) / f"{prefix}_shap_blocks.csv", encoding="utf-8-sig")
    log("    SHAP по блокам признаков (доля среднего |SHAP|, train все / train фрод / test фрод): " + "; ".join(
        f"{b} {r['train_share_all']:.1%} / {r['train_share_fraud']:.1%} / {r['test_share_fraud']:.1%}"
        for b, r in blocks.iterrows()))
    if cats:
        pd.concat(cats, ignore_index=True).to_csv(Path(out_dir) / f"{prefix}_shap_by_category.csv",
                                                  index=False, encoding="utf-8-sig")
    plot_shap(table, Path(out_dir) / f"{prefix}_shap_importance.png")
    for part in ("train", "test"):
        top = table.sort_values(f"{part}_mean_abs_shap_all", ascending=False).head(5)
        log(f"    SHAP {part}, топ-5 (средний |SHAP| по всем операциям): " + ", ".join(
            f"{f} {v:.3f}" for f, v in top[f"{part}_mean_abs_shap_all"].items()))
    log(f"    [SHAP: {time.time() - t0:.0f} с]")


def finalize(cfg, variant, params, cv, data, s, out_dir, last_slice, last_period, prefix=None):
    """Порог по OOF; обучение (window / full); единственная оценка на test."""
    thr, f1_val = best_f1_threshold(cv["oof_y"], cv["oof_p"])
    v05 = threshold_metrics(cv["oof_y"], cv["oof_p"], s.decision_threshold)
    vth = threshold_metrics(cv["oof_y"], cv["oof_p"], thr)
    log(f"\n  [{variant}] порог по out-of-fold предсказаниям: {thr:.4f} (F1 на валидации {f1_val:.4f})")
    rows, probs, monthly, groups = [], {}, [], []
    for how in s.final_train:
        sl = last_slice if how == "window" else slice(0, len(data.y_train))
        X_fit, y_fit = data.train_df.iloc[sl], data.y_train[sl]
        period = last_period if how == "window" else (
            f"{pd.Timestamp(data.dates_train[0]):%Y-%m} — {pd.Timestamp(data.dates_train[-1]):%Y-%m}")
        model = make_pipeline(cfg, params, y_fit, s)
        t0 = time.time()
        model.fit(X_fit, y_fit)
        fit_sec = time.time() - t0

        model.named_steps["enc"].set_params(verbose=True)
        t0 = time.perf_counter()
        prob = model.predict_proba(data.test_df)[:, 1].astype(np.float32)
        batch_sec = time.perf_counter() - t0
        model.named_steps["enc"].set_params(verbose=False)
        lat = single_latency(model, data.test_df, s.latency_single_n, s.random_state)

        fap = FastAP(data.y_test, prob)
        pr_auc = float(average_precision_score(data.y_test, prob))
        ci_lo, ci_hi = fap.bootstrap(s.bootstrap_n, s.random_state)
        roc = float(roc_auc_score(data.y_test, prob))
        m05 = threshold_metrics(data.y_test, prob, s.decision_threshold)
        mth = threshold_metrics(data.y_test, prob, thr)
        mon = monthly_pr_auc(data.y_test, prob, data.dates_test)
        mon.insert(0, "train", how)
        mon.insert(0, "variant", variant)
        monthly.append(mon)

        key = f"{variant}_{how}"
        probs[key] = prob
        grp = None
        if "merchant_state" in data.test_df.columns:
            grp = by_group_recall(data.y_test, prob, data.test_df["merchant_state"], thr, s, top=0)
            grp.insert(0, "train", how)
            grp.insert(0, "variant", variant)
            groups.append(grp)
        feature_importance(model).to_csv(Path(out_dir) / f"{prefix or cfg.name}_feature_importance_{key}.csv",
                                         index=False, encoding="utf-8-sig")
        log(f"  [{variant} | обучение: {how}, {period}, {len(y_fit):,} строк, фрод {int(y_fit.sum()):,}]")
        log(f"    TEST PR-AUC = {pr_auc:.4f} (95% ДИ {ci_lo:.4f}–{ci_hi:.4f}) | ROC-AUC = {roc:.4f}")
        log(f"    порог 0,5:   P={m05['precision']:.4f} R={m05['recall']:.4f} F1={m05['f1']:.4f} "
            f"(TP {m05['tp']:,}, FP {m05['fp']:,}, FN {m05['fn']:,})")
        log(f"    порог {thr:.3f}: P={mth['precision']:.4f} R={mth['recall']:.4f} F1={mth['f1']:.4f} "
            f"(TP {mth['tp']:,}, FP {mth['fp']:,}, FN {mth['fn']:,})")
        log(f"    PR-AUC по месяцам test: среднее {mon['pr_auc'].mean():.4f}, ст. откл. {mon['pr_auc'].std():.4f}, "
            f"мин. {mon['pr_auc'].min():.4f} ({mon.loc[mon['pr_auc'].idxmin(), 'month']}), "
            f"макс. {mon['pr_auc'].max():.4f}")
        if grp is not None and len(grp):
            top3 = ", ".join(f"{r['merchant_state']}: найдено {r['recall@thr']:.0%} из {r['fraud']:,}"
                             for _, r in grp.head(3).iterrows())
            log(f"    фрод по merchant_state (порог {thr:.3f}): {top3}")
        log(f"    обучение {fit_sec:.0f} с | предсказание test {batch_sec:.1f} с "
            f"({batch_sec / len(data.y_test) * 1e6:.2f} мкс/транзакция) | одиночная транзакция: "
            f"p50 {lat['p50_ms']:.2f} мс, p95 {lat['p95_ms']:.2f} мс")

        rows.append({
            "Experiment": cfg.name, "Variant": variant, "Train": how, "Train period": period,
            "Train rows": len(y_fit), "Train fraud": int(y_fit.sum()),
            "CV PR-AUC mean": round(cv["mean"], 4), "CV PR-AUC std": round(cv["std"], 4),
            "CV PR-AUC min": round(cv["min"], 4), "CV PR-AUC max": round(cv["max"], 4),
            "Test PR-AUC": round(pr_auc, 4), "Test PR-AUC CI low": round(ci_lo, 4),
            "Test PR-AUC CI high": round(ci_hi, 4), "Test ROC-AUC": round(roc, 4),
            "Monthly PR-AUC mean": round(float(mon["pr_auc"].mean()), 4),
            "Monthly PR-AUC std": round(float(mon["pr_auc"].std()), 4),
            "Monthly PR-AUC min": round(float(mon["pr_auc"].min()), 4),
            "P@0.5": round(m05["precision"], 4), "R@0.5": round(m05["recall"], 4), "F1@0.5": round(m05["f1"], 4),
            "Threshold (val)": round(thr, 4), "F1 val": round(f1_val, 4),
            "Val P@0.5": round(v05["precision"], 4), "Val R@0.5": round(v05["recall"], 4),
            "Val F1@0.5": round(v05["f1"], 4),
            "Val P@thr": round(vth["precision"], 4), "Val R@thr": round(vth["recall"], 4),
            "Val F1@thr": round(vth["f1"], 4),
            "P@thr": round(mth["precision"], 4), "R@thr": round(mth["recall"], 4), "F1@thr": round(mth["f1"], 4),
            "TP@0.5": m05["tp"], "FP@0.5": m05["fp"], "FN@0.5": m05["fn"],
            "TP@thr": mth["tp"], "FP@thr": mth["fp"], "FN@thr": mth["fn"],
            "Fit time, s": round(fit_sec, 1),
            "Batch latency, us/tx": round(batch_sec / len(data.y_test) * 1e6, 3),
            "Single latency p50, ms": round(lat["p50_ms"], 3),
            "Single latency p95, ms": round(lat["p95_ms"], 3),
            "Params": json.dumps(params, ensure_ascii=False),
        })
        if variant == "tuned" and how == "full":          # основной вариант
            pfx = prefix or cfg.name
            if s.save_model:
                import joblib
                joblib.dump(model, Path(out_dir) / f"{pfx}_model_{key}.joblib")
                model.named_steps["clf"].get_booster().save_model(str(Path(out_dir) / f"{pfx}_model_{key}.json"))
                log(f"    модель сохранена: {pfx}_model_{key}.joblib (+ .json)")
            if s.shap:
                try:
                    shap_analysis(model, data, prob, thr, s, out_dir, pfx)
                except Exception as e:   # SHAP не должен ломать эксперимент
                    log(f"    [ВНИМАНИЕ] SHAP не рассчитан: {e}")
        del model
    return rows, probs, monthly, groups


# =============================================================================
# 8. ГРАФИК УСТОЙЧИВОСТИ
# =============================================================================

def plot_stability(cfg, cv_df: pd.DataFrame, monthly_df: pd.DataFrame, out_dir, prefix=None) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    ax = axes[0]
    for variant, g in cv_df.dropna(subset=["pr_auc"]).groupby("variant"):
        ax.plot(g["fold"], g["pr_auc"], marker="o", label=variant)
    ax.set_xlabel("Фолд (скользящее окно)")
    ax.set_ylabel("PR-AUC на проверочном окне")
    ax.set_title("Валидация по скользящим окнам")
    ax.grid(alpha=0.3)
    ax.legend()
    ax = axes[1]
    for (variant, how), g in monthly_df.groupby(["variant", "train"]):
        ax.plot(g["month"], g["pr_auc"], marker=".", label=f"{variant}, {how}")
    ax.set_xlabel("Месяц test")
    ax.set_ylabel("PR-AUC")
    ax.set_title("PR-AUC по месяцам test")
    ax.tick_params(axis="x", rotation=90)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.suptitle(cfg.title)
    fig.tight_layout()
    _save_figure(fig, Path(out_dir) / f"{prefix or cfg.name}_stability.png")


# =============================================================================
# 9. ПАРНОЕ СРАВНЕНИЕ С БАЗОВЫМ ЭКСПЕРИМЕНТОМ
# =============================================================================

def _first_existing(d: Path, names) -> Path | None:
    return next((d / n for n in names if (d / n).exists()), None)


def compare_with_base(cfg, s: RunSettings, result_root, out_dir: Path, pfx: str,
                      fold_table: pd.DataFrame, data, prob_test: np.ndarray, thr: float) -> None:
    """
    Сравнение основного варианта (tuned + full) с тем же вариантом базового эксперимента:
    1) валидация — разности метрик по тем же 15 окнам и критерий Уилкоксона (парный);
    2) test — разность PR-AUC с 95% ДИ по парному бутстрепу (одинаковые веса для обеих
       моделей), метрики при собственных порогах моделей, PR-AUC по месяцам.
    """
    base = cfg.compare_to
    bdir = Path(result_root) / (f"{base}_{DATASET_VERSION}" + ("_quick" if s.quick else ""))
    log(f"\n[СРАВНЕНИЕ] {cfg.name} против {base} (основной вариант tuned + full), результаты {base}: {bdir}")
    f_folds = _first_existing(bdir, [f"{base}_main_cv_fold_metrics.csv", f"{base}_cv_fold_metrics.csv"])
    f_probs = _first_existing(bdir, [f"{base}_main_test_probs.npz", f"{base}_test_probs.npz"])
    f_res = _first_existing(bdir, [f"{base}_main_results.csv", f"{base}_results.csv"])
    if f_folds is None or f_probs is None or f_res is None:
        log(f"  [ВНИМАНИЕ] нет результатов {base} в {bdir} — сравнение пропущено. "
            f"Запустите {base} в том же режиме (--quick / полный), затем повторите")
        return
    names = {"pr_auc": "PR-AUC", "precision@thr": "Precision (порог)", "recall@thr": "Recall (порог)",
             "f1@thr": "F1 (порог)"}

    # --- 1. Валидация: те же окна ---
    b = pd.read_csv(f_folds)
    b = b[(b["variant"] == "tuned") & pd.to_numeric(b["fold"], errors="coerce").notna()].copy()
    n = fold_table[pd.to_numeric(fold_table["fold"], errors="coerce").notna()].copy()
    b["fold"], n["fold"] = b["fold"].astype(int), n["fold"].astype(int)
    m = n.merge(b, on="fold", suffixes=("_new", "_base"))
    if len(m) != len(n) or not (m["fraud_val_new"].astype(int) == m["fraud_val_base"].astype(int)).all():
        log("  [ВНИМАНИЕ] проверочные окна экспериментов не совпадают — сравнение по фолдам пропущено")
    else:
        try:
            from scipy.stats import wilcoxon
        except ImportError:
            wilcoxon = None
        per_fold = m[["fold", "val_period_new", "fraud_val_new"]].rename(
            columns={"val_period_new": "val_period", "fraud_val_new": "fraud_val"})
        summary = []
        for c, title in names.items():
            nv, bv = m[f"{c}_new"].astype(float), m[f"{c}_base"].astype(float)
            d = nv - bv
            per_fold[f"{c}_{base}"], per_fold[f"{c}_{cfg.name}"], per_fold[f"{c}_diff"] = bv, nv, d.round(4)
            pval = np.nan
            if wilcoxon is not None and (d != 0).any():
                pval = float(wilcoxon(nv, bv, alternative="two-sided").pvalue)
            summary.append({"metric": title, f"{base} mean": round(bv.mean(), 4), f"{base} std": round(bv.std(ddof=0), 4),
                            f"{cfg.name} mean": round(nv.mean(), 4), f"{cfg.name} std": round(nv.std(ddof=0), 4),
                            "diff mean": round(d.mean(), 4), "diff median": round(d.median(), 4),
                            "folds better": int((d > 0).sum()), "folds worse": int((d < 0).sum()),
                            "Wilcoxon p": round(pval, 4) if pval == pval else np.nan})
        per_fold.to_csv(out_dir / f"{pfx}_vs_{base}_folds.csv", index=False, encoding="utf-8-sig")
        sm = pd.DataFrame(summary)
        sm.to_csv(out_dir / f"{pfx}_vs_{base}_validation.csv", index=False, encoding="utf-8-sig")
        log(f"  Валидация ({len(m)} окон; разность = {cfg.name} − {base}; критерий Уилкоксона, парный):")
        for _, r in sm.iterrows():
            log(f"    {r['metric']:<18} {r[f'{base} mean']:.4f} -> {r[f'{cfg.name} mean']:.4f}  "
                f"разность {r['diff mean']:+.4f} (медиана {r['diff median']:+.4f}); лучше в {r['folds better']}, "
                f"хуже в {r['folds worse']} окнах; p = {r['Wilcoxon p']}")

    # --- 2. Test: те же операции ---
    z = np.load(f_probs)
    same = (len(z["y_test"]) == len(data.y_test) and np.array_equal(z["y_test"], data.y_test)
            and np.array_equal(z["dates_test"], data.dates_test.astype("datetime64[s]").astype(np.int64)))
    if not same or "tuned_full" not in z.files:
        log("  [ВНИМАНИЕ] тестовые выборки экспериментов не совпадают (или нет варианта tuned_full) — "
            "сравнение на test пропущено")
        return
    pb = z["tuned_full"].astype(np.float32)
    if "thr_tuned" in z.files:                     # точный порог (файлы, сохранённые новой версией)
        thr_b = float(z["thr_tuned"])
    else:                                          # порог из сводной таблицы (округлён до 4 знаков)
        rb = pd.read_csv(f_res)
        rb = rb[(rb["Variant"] == "tuned") & (rb["Train"] == "full")]
        thr_b = float(rb["Threshold (val)"].iloc[0]) if len(rb) else 0.5
    fa_b, fa_n = FastAP(data.y_test, pb), FastAP(data.y_test, prob_test)
    ap_b, ap_n = fa_b.score(), fa_n.score()
    rng = np.random.default_rng(s.random_state)
    diffs, vb, vn = [], [], []
    for _ in range(s.bootstrap_n):
        w = rng.poisson(1.0, len(data.y_test)).astype(np.float32)
        x, y = fa_b.score(w), fa_n.score(w)
        vb.append(x); vn.append(y); diffs.append(y - x)
    diffs = np.asarray(diffs)
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    p_boot = float(min(1.0, 2 * min(np.nanmean(diffs <= 0), np.nanmean(diffs >= 0))))
    rows = [{"metric": "PR-AUC", base: round(ap_b, 4), cfg.name: round(ap_n, 4), "diff": round(ap_n - ap_b, 4),
             "diff CI low": round(float(lo), 4), "diff CI high": round(float(hi), 4), "bootstrap p": round(p_boot, 4)}]
    mb, mn = threshold_metrics(data.y_test, pb, thr_b), threshold_metrics(data.y_test, prob_test, thr)
    rows.append({"metric": "Порог (из валидации)", base: round(thr_b, 4), cfg.name: round(thr, 4)})
    for k, title in (("precision", "Precision (порог)"), ("recall", "Recall (порог)"), ("f1", "F1 (порог)"),
                     ("tp", "TP"), ("fp", "FP"), ("fn", "FN")):
        rows.append({"metric": title, base: round(mb[k], 4), cfg.name: round(mn[k], 4),
                     "diff": round(mn[k] - mb[k], 4)})
    tt = pd.DataFrame(rows)
    tt.to_csv(out_dir / f"{pfx}_vs_{base}_test.csv", index=False, encoding="utf-8-sig")
    mon = monthly_pr_auc(data.y_test, pb, data.dates_test)[["month", "n", "fraud", "pr_auc"]].rename(
        columns={"pr_auc": f"pr_auc_{base}"})
    mon[f"pr_auc_{cfg.name}"] = monthly_pr_auc(data.y_test, prob_test, data.dates_test)["pr_auc"].to_numpy()
    mon["diff"] = mon[f"pr_auc_{cfg.name}"] - mon[f"pr_auc_{base}"]
    mon.round(4).to_csv(out_dir / f"{pfx}_vs_{base}_test_monthly.csv", index=False, encoding="utf-8-sig")
    log(f"  Test: PR-AUC {ap_b:.4f} -> {ap_n:.4f}, разность {ap_n - ap_b:+.4f} "
        f"(95% ДИ парного бутстрепа {lo:+.4f}…{hi:+.4f}, p = {p_boot:.4f})")
    log(f"        при собственных порогах: P {mb['precision']:.4f} -> {mn['precision']:.4f}, "
        f"R {mb['recall']:.4f} -> {mn['recall']:.4f}, F1 {mb['f1']:.4f} -> {mn['f1']:.4f}; "
        f"TP {mb['tp']:,} -> {mn['tp']:,}, FP {mb['fp']:,} -> {mn['fp']:,}")
    log(f"        по месяцам: PR-AUC выше в {int((mon['diff'] > 0).sum())} из {mon['diff'].notna().sum()} месяцев, "
        f"средняя разность {mon['diff'].mean():+.4f}")


# =============================================================================
# 10. ПОЛНЫЙ ЦИКЛ ЭКСПЕРИМЕНТА
# =============================================================================

def run_experiment(cfg: ExperimentConfig, s: RunSettings, result_root: str,
                   dataset_dir: str | None = None, rebuild: bool = False) -> pd.DataFrame:
    t_all = time.time()
    if s.main_only:
        s.final_train = ("full",)
    out_dir = Path(result_root) / (f"{cfg.name}_{DATASET_VERSION}" + ("_quick" if s.quick else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    # Файлы режима main_only получают префикс <exp>_main, чтобы не перезаписать полный прогон;
    # база Optuna и описание окон общие.
    pfx = cfg.name + ("_main" if s.main_only else "")
    warnings.filterwarnings("ignore", category=UserWarning)
    log("=" * 78)
    log(f"  {cfg.title}")
    log("=" * 78)

    data = load_data(s, dataset_dir, rebuild, loader=cfg.data_loader)
    log(f"[DATA] датасет: {data.dataset_dir} | признаков: {data.train_df.shape[1]}")
    if s.quick:
        subsample_quick(data, s)
        log("[QUICK] быстрая проверка: 10% train, 20% test — результаты НЕ для диплома")
    log(f"[DATA] train {len(data.y_train):,} (фрод {int(data.y_train.sum()):,}, {data.y_train.mean() * 100:.4f}%) | "
        f"test {len(data.y_test):,} (фрод {int(data.y_test.sum()):,}, {data.y_test.mean() * 100:.4f}%)")

    wins = make_windows(data.dates_train, s.window_train, s.window_val, s.window_step)
    wt = windows_table(wins, data.y_train)
    wt.to_csv(out_dir / f"{cfg.name}_windows.csv", index=False, encoding="utf-8-sig")
    last_sl, lw_from, lw_to = last_window(data.dates_train, s.window_train)
    last_period = f"{lw_from} — {lw_to}"
    log(f"[CV] скользящее окно {s.window_train} → {s.window_val} мес., шаг {s.window_step}: фолдов {len(wins)}; "
        f"обучение ~{int(wt['n_train'].median()):,} строк (фрод ~{int(wt['fraud_train'].median()):,}), "
        f"проверка: фрод от {wt['fraud_val'].min():,} до {wt['fraud_val'].max():,}")
    log(f"[CV] последнее окно train (финальное обучение 'window'): {last_period}, "
        f"{last_sl.stop - last_sl.start:,} строк, фрод {int(data.y_train[last_sl].sum()):,}")

    spw_max = float((data.y_train == 0).sum() / max((data.y_train == 1).sum(), 1))
    settings = {"experiment": cfg.name, "title": cfg.title, **asdict(s),
                "dataset_dir": getattr(data, "dataset_dir", ""), "n_folds": len(wins),
                "last_window": last_period, "default_params": {**DEFAULT_PARAMS, **cfg.default_extra, **cfg.fixed_params},
                "n_rows": {"train": int(len(data.y_train)), "test": int(len(data.y_test))},
                "n_fraud": {"train": int(data.y_train.sum()), "test": int(data.y_test.sum())},
                "scale_pos_weight_max": spw_max}
    (out_dir / f"{pfx}_settings.json").write_text(json.dumps(settings, ensure_ascii=False, indent=2),
                                                     encoding="utf-8")
    rows, probs, cv_rows, monthly, by_state = [], {}, [], [], []
    fold_tables = {}
    default_params = {**DEFAULT_PARAMS, **cfg.default_extra, **cfg.fixed_params}
    if s.main_only:
        log("[MODE] только основной вариант: подобранная конфигурация + обучение на всём train "
            "(исходная конфигурация оценивается на валидации как попытка 0 Optuna)")

    # --- A. Параметры по умолчанию (дополнительный вариант) ---
    t_cv = None
    if not s.main_only:
        log(f"\n[A] Параметры по умолчанию: {default_params}")
        t0 = time.time()
        cv_def = cross_validate(cfg, default_params, data.train_df, data.y_train, wins, s, collect_oof=True)
        t_cv = time.time() - t0
        log(f"  CV PR-AUC = {cv_def['mean']:.4f} ± {cv_def['std']:.4f} (мин. {cv_def['min']:.4f}, "
            f"макс. {cv_def['max']:.4f}) [{t_cv / 60:.1f} мин]")
        cv_rows += [{"variant": "default", **f} for f in cv_def["folds"]]
        fold_tables["default"], _ = fold_metrics(cv_def, s)
        log_fold_metrics("default", fold_tables["default"])
        r, p, m, g = finalize(cfg, "default", default_params, cv_def, data, s, out_dir, last_sl, last_period, prefix=pfx)
        rows += r; probs.update(p); monthly += m; by_state += g

    # --- B. Подбор гиперпараметров ---
    timing = (f" Один прогон CV с параметрами по умолчанию занял {t_cv / 60:.1f} мин;" if t_cv else "")
    log(f"\n[B] Подбор гиперпараметров (Optuna, {s.n_trials} попыток).{timing} Попытки с большим "
        f"числом деревьев дольше, неудачные останавливаются досрочно.")
    study = run_hpo(cfg, data.train_df, data.y_train, wins, s, out_dir, spw_max)
    study.trials_dataframe().to_csv(out_dir / f"{pfx}_optuna_trials.csv", index=False)
    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not complete:
        raise RuntimeError("Нет завершённых попыток подбора")
    best = max(complete, key=lambda t: t.value)
    trial0 = next((t for t in complete if t.number == 0), None)
    cv_trial0 = float(trial0.value) if trial0 is not None else np.nan
    if trial0 is not None:
        log(f"\n  Исходная конфигурация (попытка 0): PR-AUC(cv) = {cv_trial0:.4f}")
    best_params = {**default_params, **best.params}   # не подбираемые параметры — как по умолчанию
    log(f"\n  Лучшая попытка {best.number}: PR-AUC(cv) = {best.value:.4f}; параметры: {_short(best.params)}")
    log("  Повторная кросс-валидация лучшей конфигурации (out-of-fold предсказания для порога):")
    cv_tun = cross_validate(cfg, best_params, data.train_df, data.y_train, wins, s, collect_oof=True)
    log(f"  CV PR-AUC = {cv_tun['mean']:.4f} ± {cv_tun['std']:.4f}")
    cv_rows += [{"variant": "tuned", **f} for f in cv_tun["folds"]]
    fold_tables["tuned"], _ = fold_metrics(cv_tun, s)
    log_fold_metrics("tuned", fold_tables["tuned"])
    r, p, m, g = finalize(cfg, "tuned", best_params, cv_tun, data, s, out_dir, last_sl, last_period, prefix=pfx)
    rows += r; probs.update(p); monthly += m; by_state += g

    # --- Сохранение ---
    res = pd.DataFrame(rows)
    res.insert(3, "Main", (res["Variant"] == "tuned") & (res["Train"] == "full"))
    res.insert(4, "CV PR-AUC default (trial 0)", round(cv_trial0, 4) if cv_trial0 == cv_trial0 else np.nan)
    res = res.sort_values("Main", ascending=False, kind="mergesort").reset_index(drop=True)
    res.to_csv(out_dir / f"{pfx}_results.csv", index=False, encoding="utf-8-sig")
    cv_df = pd.DataFrame(cv_rows)
    pd.concat([t.assign(variant=v) for v, t in fold_tables.items()], ignore_index=True).to_csv(
        out_dir / f"{pfx}_cv_fold_metrics.csv", index=False, encoding="utf-8-sig")
    thesis_fold_table(fold_tables).to_csv(out_dir / f"{pfx}_table_validation_folds.csv",
                                          index=False, encoding="utf-8-sig", sep=";", decimal=",")
    cv_df.to_csv(out_dir / f"{pfx}_cv_folds.csv", index=False, encoding="utf-8-sig")
    mon_df = pd.concat(monthly, ignore_index=True)
    mon_df.to_csv(out_dir / f"{pfx}_test_monthly.csv", index=False, encoding="utf-8-sig")
    if by_state:
        pd.concat(by_state, ignore_index=True).to_csv(out_dir / f"{pfx}_test_by_merchant_state.csv",
                                                      index=False, encoding="utf-8-sig")
    thr_tuned, _ = best_f1_threshold(cv_tun["oof_y"], cv_tun["oof_p"])
    np.savez_compressed(out_dir / f"{pfx}_test_probs.npz", y_test=data.y_test, thr_tuned=np.float64(thr_tuned),
                        dates_test=data.dates_test.astype("datetime64[s]").astype(np.int64), **probs)
    plot_stability(cfg, cv_df, mon_df, out_dir, pfx)
    if cfg.compare_to:
        try:
            thr_main, _ = best_f1_threshold(cv_tun["oof_y"], cv_tun["oof_p"])
            compare_with_base(cfg, s, result_root, out_dir, pfx, fold_tables["tuned"], data,
                              probs["tuned_full"], thr_main)
        except Exception as e:      # сравнение не должно обесценить уже сохранённые результаты
            log(f"  [ВНИМАНИЕ] сравнение с {cfg.compare_to} не выполнено: {type(e).__name__}: {e}")

    cols = ["Main", "Variant", "Train", "CV PR-AUC mean", "CV PR-AUC std", "Test PR-AUC", "Test PR-AUC CI low",
            "Test PR-AUC CI high", "Monthly PR-AUC mean", "Monthly PR-AUC std", "F1@0.5",
            "Threshold (val)", "Val P@thr", "Val R@thr", "Val F1@thr", "P@thr", "R@thr", "F1@thr",
            "Fit time, s", "Single latency p50, ms"]
    log("\n" + "=" * 78)
    log(f"  СВОДНАЯ ТАБЛИЦА — {cfg.title}  (Main = основной вариант: tuned + full)")
    log("=" * 78)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        log(res[cols].to_string(index=False))
    log("=" * 78)
    log(f"[INFO] Результаты: {out_dir}  [всего {(time.time() - t_all) / 60:.1f} мин]")
    return res