"""
complex_analysis.py
===================
Комплексный анализ результатов экспериментов 1–4 (раздел «Комплексный анализ результатов
экспериментов»). Модели не обучаются: используются сохранённые результаты экспериментов,
датасет с инженерией признаков (dataset_v3_fe, для EDA тестовой выборки) и, если есть,
OOF-предсказания на валидации из collect_oof.py.

Разделы (номера совпадают с подразделами текста):
  A. Сводная таблица результатов экспериментов 1–4
  B. EDA тестовой выборки и сдвиг распределения train -> test
  C. Факторный анализ 2×2 (инженерия признаков × SMOTE) и статистическая значимость
  D. Анализ по сегментам мошенничества (механизм влияния SMOTE)
  E. Эффект подбора гиперпараметров (Optuna)
  F. Различия конфигураций и порогов классификации

Запуск (после всех экспериментов; collect_oof.py — по желанию, для раздела D на валидации):
    python complex_analysis.py
    python complex_analysis.py --bootstrap 2000          # больше повторов бутстрепа
    python complex_analysis.py --skip-eda                # без чтения датасета (только результаты)

Нужные файлы в RESULT_DIR/<exp>_v3 (exp = exp1..exp4):
    <exp>_main_results.csv, <exp>_main_cv_fold_metrics.csv, <exp>_main_test_probs.npz,
    <exp>_main_optuna_trials.csv (или <exp>_optuna_trials.csv), <exp>_main_settings.json;
    из полного прогона (без --main-only): <exp>_results.csv, <exp>_cv_folds.csv, <exp>_test_probs.npz;
    из collect_oof.py: <exp>_oof.npz.
Результаты: RESULT_DIR/complex_v3 — CSV-таблицы, рисунки fig_cx_*.png и отчёт complex_report.txt.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, precision_recall_curve

warnings.filterwarnings("ignore", category=RuntimeWarning)

DATASET_VERSION = "v3"
EXPS = ["exp1", "exp2", "exp3", "exp4"]
LABEL = {"exp1": "Эксп. 1 (базовый)", "exp2": "Эксп. 2 (FE)", "exp3": "Эксп. 3 (SMOTE)",
         "exp4": "Эксп. 4 (FE + SMOTE)"}
SHORT = {"exp1": "1", "exp2": "2", "exp3": "3", "exp4": "4"}
SEGMENTS = ["Италия", "онлайн", "прочие офлайн"]
VAL_SEGMENTS = ["Online Transaction", "Swipe Transaction", "Chip Transaction"]
VAL_SEG_RU = {"Online Transaction": "онлайн", "Swipe Transaction": "магнитная полоса",
              "Chip Transaction": "чип"}

BLUE, ORANGE, GREEN, PURPLE = "#257de0", "#f47230", "#2e9e5b", "#8a5cc2"
INK, MUTED, GRID = "#262626", "#8c8c8c", "#e7e7e7"
COLOR = {"exp1": BLUE, "exp2": GREEN, "exp3": ORANGE, "exp4": PURPLE}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "legend.frameon": False})


def comma(d):
    return FuncFormatter(lambda v, _: f"{v:.{d}f}".replace(".", ","))


def c3(v):
    return f"{v:.3f}".replace(".", ",")


# =============================================================================
# ОТЧЁТ
# =============================================================================

class Report:
    def __init__(self):
        self.lines = []

    def __call__(self, msg: str = ""):
        print(msg, flush=True)
        self.lines.append(msg)

    def save(self, path: Path):
        path.write_text("\n".join(self.lines), encoding="utf-8")


log = Report()


def save_csv(df: pd.DataFrame, out: Path, name: str) -> None:
    df.to_csv(out / name, index=False, encoding="utf-8-sig")


def save_fig(fig, out: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out / name, dpi=300)
    plt.close(fig)


# =============================================================================
# МЕТРИКИ И СТАТИСТИКА
# =============================================================================

class FastAP:
    """Average Precision (PR-AUC) для бутстрепа с весами Пуассона(1) — как в experiment_core."""

    def __init__(self, y: np.ndarray, p: np.ndarray):
        self.order = np.argsort(-p, kind="mergesort")
        ps = p[self.order]
        self.ys = y[self.order].astype(np.float64)
        self.starts = np.r_[0, np.flatnonzero(np.diff(ps)) + 1]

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
        prec = np.divide(tp, n, out=np.zeros_like(tp), where=n > 0)
        rec = tp / tp[-1]
        return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    i = int(np.argmax(f1[:-1]))
    return float(thr[i]), float(f1[i])


def thr_metrics(y, p, thr):
    pred = p >= thr
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def ap(y, p):
    return float(average_precision_score(y, p)) if y.sum() else float("nan")


def wilcox_p(x, y=None) -> float:
    d = np.asarray(x, float) - (0 if y is None else np.asarray(y, float))
    d = d[~np.isnan(d)]
    if len(d) < 2 or not (d != 0).any():
        return float("nan")
    return float(wilcoxon(d, alternative="two-sided").pvalue)


def holm(pvals) -> np.ndarray:
    p = np.asarray(pvals, float)
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    idx = np.flatnonzero(ok)
    order = idx[np.argsort(p[ok])]
    m, running = len(order), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def boot_p(d: np.ndarray) -> float:
    d = d[~np.isnan(d)]
    return float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))


def psi(expected: np.ndarray, actual: np.ndarray, eps: float = 1e-6) -> float:
    e = np.clip(expected, eps, None)
    a = np.clip(actual, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


# =============================================================================
# ЗАГРУЗКА РЕЗУЛЬТАТОВ
# =============================================================================

def first_existing(d: Path, names) -> Path | None:
    return next((d / n for n in names if (d / n).exists()), None)


def read_npz(path: Path | None) -> dict | None:
    if path is None:
        return None
    z = np.load(path)
    return {k: z[k] for k in z.files}


class Exp:
    def __init__(self, root: Path, name: str):
        self.name = name
        self.dir = root / f"{name}_{DATASET_VERSION}"
        d = self.dir
        f = first_existing(d, [f"{name}_main_results.csv", f"{name}_results.csv"])
        if f is None:
            raise FileNotFoundError(f"нет {name}_main_results.csv в {d}")
        res = pd.read_csv(f)
        self.main = res[(res["Variant"] == "tuned") & (res["Train"] == "full")].iloc[0]
        f = d / f"{name}_results.csv"
        self.full = pd.read_csv(f) if f.exists() else None
        f = first_existing(d, [f"{name}_main_cv_fold_metrics.csv", f"{name}_cv_fold_metrics.csv"])
        fm = pd.read_csv(f)
        fm = fm[(fm["variant"] == "tuned") & pd.to_numeric(fm["fold"], errors="coerce").notna()].copy()
        fm["fold"] = fm["fold"].astype(float).astype(int)
        self.folds = fm.sort_values("fold").reset_index(drop=True)
        f = d / f"{name}_cv_folds.csv"
        self.cv_folds = pd.read_csv(f) if f.exists() else None
        f = first_existing(d, [f"{name}_main_optuna_trials.csv", f"{name}_optuna_trials.csv"])
        self.trials = pd.read_csv(f) if f is not None else None
        f = first_existing(d, [f"{name}_main_settings.json", f"{name}_settings.json"])
        self.settings = json.loads(f.read_text(encoding="utf-8")) if f is not None else {}
        self.probs_main = read_npz(first_existing(d, [f"{name}_main_test_probs.npz", f"{name}_test_probs.npz"]))
        self.probs_full = read_npz(d / f"{name}_test_probs.npz" if (d / f"{name}_test_probs.npz").exists() else None)
        self.oof = read_npz(d / f"{name}_oof.npz" if (d / f"{name}_oof.npz").exists() else None)
        self.params = json.loads(self.main["Params"]) if isinstance(self.main.get("Params"), str) else {}

    @property
    def p_test(self) -> np.ndarray:
        return self.probs_main["tuned_full"].astype(np.float64)

    @property
    def thr(self) -> float:
        z = self.probs_main
        return float(z["thr_tuned"]) if "thr_tuned" in z else float(self.main["Threshold (val)"])

    def variant_test(self, variant: str, train: str) -> float:
        if self.full is None:
            return float("nan")
        r = self.full[(self.full["Variant"] == variant) & (self.full["Train"] == train)]
        return float(r["Test PR-AUC"].iloc[0]) if len(r) else float("nan")


# =============================================================================
# ДАТАСЕТ (для EDA и сегментов) — читается напрямую, без зависимостей от версии предобработки
# =============================================================================

EDA_COLS = ["date", "is_fraud", "use_chip", "merchant_state", "mcc", "card_has_chip", "amount_abs",
            "is_refund", "hour", "is_new_merchant", "is_new_state", "is_new_mcc", "is_foreign_merchant",
            "card_tx_24h", "card_tx_1h", "log_secs_since_prev", "amount_vs_client_mean",
            "client_online_share", "card_errors_24h", "amount_to_limit"]


def read_split(d: Path, name: str) -> pd.DataFrame:
    p = d / f"{name}.parquet"
    if p.exists():
        import pyarrow.parquet as pq
        cols = [c for c in pq.read_schema(p).names if c in EDA_COLS or c.startswith("err_")]
        df = pd.read_parquet(p, columns=cols)
    else:
        p = d / f"{name}.csv.gz"
        if not p.exists():
            raise FileNotFoundError(f"нет {name}.parquet / {name}.csv.gz в {d}")
        df = pd.read_csv(p, usecols=lambda c: c in EDA_COLS or c.startswith("err_"), parse_dates=["date"])
    df["date"] = pd.to_datetime(df["date"])
    return df


def segment(ms: pd.Series) -> np.ndarray:
    m = ms.astype("object")
    return np.where(m.isna(), "онлайн", np.where(m == "Italy", "Италия", "прочие офлайн"))


def month_bounds(dates) -> tuple[list[str], np.ndarray]:
    per = pd.DatetimeIndex(dates).to_period("M")
    codes = per.year.to_numpy() * 12 + per.month.to_numpy()
    starts = np.r_[0, np.flatnonzero(np.diff(codes)) + 1]
    return [str(per[i]) for i in starts], np.r_[starts, len(codes)]


def make_windows(dates, n_train=12, n_val=3, step=3):
    months, b = month_bounds(dates)
    wins = []
    for k, s in enumerate(range(0, len(months) - n_train - n_val + 1, step), 1):
        t1, v1 = s + n_train, s + n_train + n_val
        wins.append({"fold": k, "val_from": months[t1], "val_to": months[v1 - 1], "va": slice(b[t1], b[v1]),
                     "tr": slice(b[s], b[t1])})
    return wins


def last_window(dates, n_train=12) -> slice:
    months, b = month_bounds(dates)
    return slice(b[max(len(months) - n_train, 0)], b[len(months)])


# =============================================================================
# A. СВОДНАЯ ТАБЛИЦА
# =============================================================================

def section_a(E: dict, out: Path) -> pd.DataFrame:
    log("\n" + "=" * 78 + "\nA. СВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ ЭКСПЕРИМЕНТОВ 1–4 (основной вариант: tuned + full)\n" + "=" * 78)
    rows = []
    for e, x in E.items():
        m, f = x.main, x.folds
        rows.append({
            "experiment": e, "label": LABEL[e],
            "cv_pr_auc_mean": f["pr_auc"].mean(), "cv_pr_auc_std": f["pr_auc"].std(ddof=0),
            "val_precision_thr": f["precision@thr"].mean(), "val_recall_thr": f["recall@thr"].mean(),
            "val_f1_thr": f["f1@thr"].mean(), "threshold": x.thr,
            "test_pr_auc": m["Test PR-AUC"], "test_ci_low": m["Test PR-AUC CI low"],
            "test_ci_high": m["Test PR-AUC CI high"], "test_roc_auc": m.get("Test ROC-AUC", np.nan),
            "test_precision_thr": m["P@thr"], "test_recall_thr": m["R@thr"], "test_f1_thr": m["F1@thr"],
            "test_tp": m.get("TP@thr", np.nan), "test_fp": m.get("FP@thr", np.nan),
            "monthly_mean": m["Monthly PR-AUC mean"], "monthly_std": m["Monthly PR-AUC std"],
            "monthly_min": m.get("Monthly PR-AUC min", np.nan),
            "test_default_full": x.variant_test("default", "full"),
            "test_tuned_window": x.variant_test("tuned", "window"),
            "test_default_window": x.variant_test("default", "window"),
            "fit_time_s": m.get("Fit time, s", np.nan), "latency_p50_ms": m.get("Single latency p50, ms", np.nan),
        })
    t = pd.DataFrame(rows)
    save_csv(t.round(4), out, "cx_A_summary.csv")
    for _, r in t.iterrows():
        log(f"  {r['label']:<22} валидация PR-AUC {r['cv_pr_auc_mean']:.3f} ± {r['cv_pr_auc_std']:.3f}, "
            f"F1@thr {r['val_f1_thr']:.3f} | test PR-AUC {r['test_pr_auc']:.3f} "
            f"[{r['test_ci_low']:.3f}–{r['test_ci_high']:.3f}], P/R/F1 {r['test_precision_thr']:.3f}/"
            f"{r['test_recall_thr']:.3f}/{r['test_f1_thr']:.3f} | порог {r['threshold']:.3f}")
        log(f"  {'':<22} test: default full {r['test_default_full']:.3f}, tuned window {r['test_tuned_window']:.3f}, "
            f"default window {r['test_default_window']:.3f} | обучение {r['fit_time_s']:.0f} с, "
            f"задержка p50 {r['latency_p50_ms']:.2f} мс")

    # Рисунок: PR-AUC на валидации (среднее по 15 окнам) и на test (с 95% ДИ)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    x = np.arange(len(t))
    ax.bar(x - 0.19, t["cv_pr_auc_mean"], 0.36, color=BLUE, label="валидация (среднее по 15 окнам)")
    err = np.vstack([t["test_pr_auc"] - t["test_ci_low"], t["test_ci_high"] - t["test_pr_auc"]])
    ax.bar(x + 0.19, t["test_pr_auc"], 0.36, color=ORANGE, label="тестовая выборка (95% ДИ)",
           yerr=err, error_kw=dict(ecolor=INK, lw=1, capsize=3))
    for xi, v, w in zip(x, t["cv_pr_auc_mean"], t["test_pr_auc"]):
        ax.text(xi - 0.19, v + 0.015, c3(v), ha="center", fontsize=8, color=INK)
        ax.text(xi + 0.19, w + 0.03, c3(w), ha="center", fontsize=8, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL[e].replace(" (", "\n(") for e in t["experiment"]], fontsize=9)
    ax.set_ylabel("PR-AUC")
    ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_formatter(comma(1))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2, fontsize=8.5)
    save_fig(fig, out, "fig_cx_summary.png")
    return t


# =============================================================================
# B. EDA ТЕСТОВОЙ ВЫБОРКИ
# =============================================================================

def section_b(tr: pd.DataFrame, te: pd.DataFrame, out: Path) -> None:
    log("\n" + "=" * 78 + "\nB. EDA ТЕСТОВОЙ ВЫБОРКИ И СДВИГ РАСПРЕДЕЛЕНИЯ TRAIN -> TEST\n" + "=" * 78)
    log("  (анализ выполнен после выбора моделей и используется только для интерпретации результатов)")
    for df in (tr, te):
        df["segment"] = segment(df["merchant_state"])
        err = [c for c in df.columns if c.startswith("err_")]
        df["has_error"] = (df[err].sum(axis=1) > 0).astype(int) if err else 0
    lw = tr.iloc[last_window(tr["date"].to_numpy())]
    groups = {"train": tr, "last_window": lw, "test": te}
    fr = {k: g[g["is_fraud"] == 1] for k, g in groups.items()}
    log(f"  train: {len(tr):,} операций, фрод {len(fr['train']):,} ({tr['is_fraud'].mean():.4%}); "
        f"последнее окно train ({lw['date'].min():%Y-%m} — {lw['date'].max():%Y-%m}): фрод {len(fr['last_window']):,}; "
        f"test: {len(te):,}, фрод {len(fr['test']):,} ({te['is_fraud'].mean():.4%})")

    # B1. Динамика мошенничества по месяцам (train + test) по сегментам
    allx = pd.concat([tr.assign(part="train"), te.assign(part="test")], ignore_index=True)
    allx["month"] = allx["date"].dt.to_period("M").astype(str)
    mon = allx.groupby(["month", "part"]).agg(n=("is_fraud", "size"), fraud=("is_fraud", "sum")).reset_index()
    seg = allx[allx["is_fraud"] == 1].groupby(["month", "segment"]).size().unstack(fill_value=0)
    for s in SEGMENTS:
        mon[f"fraud_{s}"] = mon["month"].map(seg[s] if s in seg else {}).fillna(0).astype(int)
    mon["prevalence_pct"] = mon["fraud"] / mon["n"] * 100
    save_csv(mon.round(4), out, "cx_B1_monthly_fraud.csv")
    it = mon[mon["month"] >= "2017-01"]
    first_it = mon[mon["fraud_Италия"] > 0]["month"].min()
    log(f"  B1. Первый месяц с мошенничеством у мерчантов в Италии: {first_it}. "
        f"Италия в train: {int(mon.loc[mon.part == 'train', 'fraud_Италия'].sum()):,} фродов, "
        f"в test: {int(mon.loc[mon.part == 'test', 'fraud_Италия'].sum()):,} из {len(fr['test']):,}")
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    xm = np.arange(len(mon))
    bottom = np.zeros(len(mon))
    for s, col in zip(SEGMENTS, (ORANGE, BLUE, MUTED)):
        v = mon[f"fraud_{s}"].to_numpy()
        ax.bar(xm, v, 1.0, bottom=bottom, color=col, label=s, linewidth=0)
        bottom += v
    k = int(np.flatnonzero(mon["part"].to_numpy() == "test")[0]) if (mon["part"] == "test").any() else len(mon)
    ax.axvline(k - 0.5, color=INK, lw=1, ls="--")
    ax.set_ylim(0, bottom.max() * 1.15)
    ax.text(k + 0.5, bottom.max() * 1.07, "тестовый период", fontsize=8.5, color=INK)
    ticks = [i for i, m in enumerate(mon["month"]) if m.endswith("-01")]
    ax.set_xticks(ticks)
    ax.set_xticklabels([mon["month"].iloc[i][:4] for i in ticks], fontsize=8.5)
    ax.set_xlim(-0.6, len(mon) - 0.4)
    ax.set_ylabel("Мошеннических операций за месяц")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=8.5, title="Мерчант", title_fontsize=8.5)
    save_fig(fig, out, "fig_cx_monthly_fraud.png")
    log("  Италия по месяцам (с 2017-01): " + ", ".join(
        f"{r.month}: {int(r['fraud_Италия'])}/{int(r.fraud)}" for _, r in it.iterrows() if r.fraud))

    # B2. Состав мошенничества: train / последнее окно / test
    def pct(df, mask):
        return float(np.mean(mask)) * 100 if len(df) else np.nan

    rows = []

    def add(feature, value, fn):
        rows.append({"feature": feature, "value": value,
                     **{f"{k}_fraud_pct": pct(fr[k], fn(fr[k])) for k in groups}})

    for s in SEGMENTS:
        add("segment", s, lambda d, s=s: d["segment"] == s)
    for v in ["Online Transaction", "Swipe Transaction", "Chip Transaction"]:
        add("use_chip", v, lambda d, v=v: d["use_chip"].astype(str) == v)
    if "card_has_chip" in tr:
        add("card_has_chip", "NO", lambda d: d["card_has_chip"].astype(str) == "NO")
    add("has_error", "1", lambda d: d["has_error"] == 1)
    for c in ("is_refund", "is_new_merchant", "is_new_mcc", "is_foreign_merchant"):
        if c in tr:
            add(c, "1", lambda d, c=c: d[c] == 1)
    if "is_new_state" in tr:
        add("is_new_state", "пропуск (онлайн)", lambda d: d["is_new_state"].isna())
        add("is_new_state", "0", lambda d: d["is_new_state"] == 0)
        add("is_new_state", "1", lambda d: d["is_new_state"] == 1)
    top_ms = pd.concat([fr["test"]["merchant_state"].astype(str).value_counts().head(4),
                        fr["train"]["merchant_state"].astype(str).value_counts().head(6)]).index.unique()
    for v in top_ms:
        if v != "nan":
            add("merchant_state", v, lambda d, v=v: d["merchant_state"].astype(str) == v)
    top_mcc = pd.concat([fr["test"]["mcc"].astype(str).value_counts().head(6),
                         fr["train"]["mcc"].astype(str).value_counts().head(6)]).index.unique()
    for v in top_mcc:
        add("mcc", v, lambda d, v=v: d["mcc"].astype(str) == v)
    comp = pd.DataFrame(rows)
    save_csv(comp.round(2), out, "cx_B2_fraud_composition.csv")
    log("  B2. Состав мошенничества, % (train / последнее окно train / test):")
    for _, r in comp.iterrows():
        log(f"      {r['feature']:<20} {str(r['value']):<20} {r['train_fraud_pct']:6.2f} / "
            f"{r['last_window_fraud_pct']:6.2f} / {r['test_fraud_pct']:6.2f}")
    num = [c for c in ("amount_abs", "card_tx_24h", "card_tx_1h", "hour", "log_secs_since_prev",
                       "amount_vs_client_mean", "client_online_share") if c in tr]
    qrows = []
    for c in num:
        r = {"feature": c}
        for k in groups:
            q = fr[k][c].quantile([0.25, 0.5, 0.75])
            r.update({f"{k}_q25": q.iloc[0], f"{k}_median": q.iloc[1], f"{k}_q75": q.iloc[2]})
        qrows.append(r)
    qt = pd.DataFrame(qrows)
    save_csv(qt.round(4), out, "cx_B2_fraud_numeric.csv")
    log("  B2. Медианы числовых признаков фрода (train / последнее окно / test): " + "; ".join(
        f"{r['feature']} {r['train_median']:.2f}/{r['last_window_median']:.2f}/{r['test_median']:.2f}"
        for _, r in qt.iterrows()))

    # B3. Проверочные окна: состав фрода и простые правила
    wins = make_windows(tr["date"].to_numpy())
    rows = []
    for w in wins:
        d = tr.iloc[w["va"]]
        f = d[d["is_fraud"] == 1]
        y = d["is_fraud"].to_numpy()
        rows.append({"fold": w["fold"], "val_period": f"{w['val_from']} — {w['val_to']}", "fraud": len(f),
                     "online_pct": float((f["segment"] == "онлайн").mean() * 100),
                     "italy_pct": float((f["segment"] == "Италия").mean() * 100),
                     "chip_pct": float((f["use_chip"].astype(str) == "Chip Transaction").mean() * 100),
                     "rule_italy_pr_auc": ap(y, (d["segment"] == "Италия").to_numpy(float)),
                     "rule_foreign_pr_auc": ap(y, d["is_foreign_merchant"].fillna(0).to_numpy(float))
                     if "is_foreign_merchant" in d else np.nan})
    yte = te["is_fraud"].to_numpy()
    rows.append({"fold": "test", "val_period": "2018-01 — 2019-10", "fraud": int(yte.sum()),
                 "online_pct": float((fr["test"]["segment"] == "онлайн").mean() * 100),
                 "italy_pct": float((fr["test"]["segment"] == "Италия").mean() * 100),
                 "chip_pct": float((fr["test"]["use_chip"].astype(str) == "Chip Transaction").mean() * 100),
                 "rule_italy_pr_auc": ap(yte, (te["segment"] == "Италия").to_numpy(float)),
                 "rule_foreign_pr_auc": ap(yte, te["is_foreign_merchant"].fillna(0).to_numpy(float))
                 if "is_foreign_merchant" in te else np.nan})
    wt = pd.DataFrame(rows)
    save_csv(wt.round(4), out, "cx_B3_windows_vs_test.csv")
    log("  B3. Состав фрода и правило «мерчант в Италии» на проверочных окнах и на test:")
    for _, r in wt.iterrows():
        log(f"      {str(r['fold']):<5} {r['val_period']:<20} фрод {r['fraud']:>5} | онлайн {r['online_pct']:5.1f}% | "
            f"Италия {r['italy_pct']:5.1f}% | чип {r['chip_pct']:5.1f}% | PR-AUC правила: Италия "
            f"{r['rule_italy_pr_auc']:.3f}, зарубежный мерчант {r['rule_foreign_pr_auc']:.3f}")

    # B4. Сдвиг распределения признаков train -> test (все операции), PSI
    rows = []
    for c in [c for c in tr.columns if c not in ("date", "is_fraud", "segment") and not c.startswith("err_")]:
        a, b = tr[c], te[c]
        if not pd.api.types.is_numeric_dtype(a) or pd.api.types.is_bool_dtype(a):
            a, b = a.astype(str), b.astype(str)
            cats = a.value_counts().head(20).index
            ea = a.where(a.isin(cats), "другое").value_counts(normalize=True)
            eb = b.where(b.isin(cats), "другое").value_counts(normalize=True)
            idx = ea.index.union(eb.index)
            v = psi(ea.reindex(idx, fill_value=0).to_numpy(), eb.reindex(idx, fill_value=0).to_numpy())
        else:
            av, bv = a.to_numpy(float), b.to_numpy(float)
            edges = np.unique(np.nanquantile(av, np.linspace(0, 1, 11)))
            if len(edges) < 2:
                continue
            ca = np.r_[np.histogram(np.clip(av[~np.isnan(av)], edges[0], edges[-1]), edges)[0], np.isnan(av).sum()]
            cb = np.r_[np.histogram(np.clip(bv[~np.isnan(bv)], edges[0], edges[-1]), edges)[0], np.isnan(bv).sum()]
            v = psi(ca / ca.sum(), cb / cb.sum())
        rows.append({"feature": c, "psi_all_ops": v})
    ps = pd.DataFrame(rows).sort_values("psi_all_ops", ascending=False)
    ps["level"] = np.where(ps["psi_all_ops"] >= 0.25, "сильный", np.where(ps["psi_all_ops"] >= 0.1, "умеренный",
                                                                         "незначительный"))
    save_csv(ps.round(4), out, "cx_B4_psi_train_test.csv")
    log("  B4. PSI train -> test (все операции), топ-8: " + ", ".join(
        f"{r.feature} {r.psi_all_ops:.3f}" for r in ps.head(8).itertuples()))


# =============================================================================
# C. ФАКТОРНЫЙ АНАЛИЗ 2×2
# =============================================================================

def effects(v: dict) -> dict:
    a1, a2, a3, a4 = (np.asarray(v[e], float) for e in EXPS)
    return {"FE (главный эффект)": ((a2 - a1) + (a4 - a3)) / 2,
            "SMOTE (главный эффект)": ((a3 - a1) + (a4 - a2)) / 2,
            "FE × SMOTE (взаимодействие)": (a4 - a3) - (a2 - a1),
            "FE без SMOTE (2 − 1)": a2 - a1, "FE при SMOTE (4 − 3)": a4 - a3,
            "SMOTE без FE (3 − 1)": a3 - a1, "SMOTE при FE (4 − 2)": a4 - a2}


def section_c(E: dict, out: Path, B: int, seed: int) -> dict:
    log("\n" + "=" * 78 + "\nC. ФАКТОРНЫЙ АНАЛИЗ 2×2: ИНЖЕНЕРИЯ ПРИЗНАКОВ × SMOTE\n" + "=" * 78)
    res = {}
    # --- C1. Валидация: 15 парных окон ---
    metrics = {"pr_auc": "PR-AUC", "precision@thr": "Precision (порог)", "recall@thr": "Recall (порог)",
               "f1@thr": "F1 (порог)"}
    base = E["exp1"].folds[["fold", "fraud_val"]]
    for e in EXPS[1:]:
        if not np.array_equal(E[e].folds["fraud_val"].to_numpy(float), base["fraud_val"].to_numpy(float)):
            log(f"  [ВНИМАНИЕ] проверочные окна {e} не совпадают с exp1 — валидация не сравнивается")
            return res
    eff_rows, pair_rows = [], []
    for mcol, mname in metrics.items():
        v = {e: E[e].folds[mcol].to_numpy(float) for e in EXPS}
        for k, d in effects(v).items():
            eff_rows.append({"metric": mname, "effect": k, "mean": d.mean(), "median": np.median(d),
                             "folds_positive": int((d > 0).sum()), "folds_negative": int((d < 0).sum()),
                             "wilcoxon_p": wilcox_p(d)})
        prs = []
        for a, b in itertools.combinations(EXPS, 2):
            d = v[b] - v[a]
            prs.append({"metric": mname, "pair": f"{SHORT[b]} − {SHORT[a]}", "mean_diff": d.mean(),
                        "folds_better": int((d > 0).sum()), "folds_worse": int((d < 0).sum()),
                        "wilcoxon_p": wilcox_p(v[b], v[a])})
        hp = holm([r["wilcoxon_p"] for r in prs])
        for r, h in zip(prs, hp):
            r["p_holm"] = h
        pair_rows += prs
    ev, pv = pd.DataFrame(eff_rows), pd.DataFrame(pair_rows)
    save_csv(ev.round(4), out, "cx_C1_validation_effects.csv")
    save_csv(pv.round(4), out, "cx_C1_validation_pairwise.csv")
    res["val"] = {e: E[e].folds["pr_auc"].mean() for e in EXPS}
    log("  C1. Валидация (15 окон), PR-AUC — эффекты (среднее; окон > 0 / < 0; критерий Уилкоксона):")
    for _, r in ev[ev["metric"] == "PR-AUC"].iterrows():
        log(f"      {r['effect']:<30} {r['mean']:+.4f}  ({r['folds_positive']}/{r['folds_negative']}), p = {r['wilcoxon_p']:.4f}")
    log("  C1. Попарные сравнения по PR-AUC (поправка Холма на 6 сравнений):")
    for _, r in pv[pv["metric"] == "PR-AUC"].iterrows():
        log(f"      {r['pair']:<6} {r['mean_diff']:+.4f}  лучше в {r['folds_better']}, хуже в {r['folds_worse']}; "
            f"p = {r['wilcoxon_p']:.4f}, p(Холм) = {r['p_holm']:.4f}")

    # --- C2. Test: парный бутстреп (одинаковые веса для всех моделей) ---
    z0 = E["exp1"].probs_main
    y = z0["y_test"].astype(np.int8)
    for e in EXPS[1:]:
        z = E[e].probs_main
        if not (np.array_equal(z["y_test"], z0["y_test"]) and np.array_equal(z["dates_test"], z0["dates_test"])):
            log(f"  [ВНИМАНИЕ] тестовые выборки {e} и exp1 не совпадают — сравнение на test пропущено")
            return res
    fa = {e: FastAP(y, E[e].p_test) for e in EXPS}
    point = {e: fa[e].score() for e in EXPS}
    rng = np.random.default_rng(seed)
    t0 = time.time()
    vals = np.empty((B, 4))
    for b in range(B):
        w = rng.poisson(1.0, len(y)).astype(np.float32)
        vals[b] = [fa[e].score(w) for e in EXPS]
    log(f"  C2. Test: парный бутстреп, {B} повторов [{time.time() - t0:.0f} с]")
    boot = {e: vals[:, i] for i, e in enumerate(EXPS)}
    eff_point = effects({e: np.array([point[e]]) for e in EXPS})
    eff_boot = effects(boot)
    rows = []
    for k in eff_point:
        d = eff_boot[k]
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        rows.append({"effect": k, "estimate": float(eff_point[k][0]), "ci_low": lo, "ci_high": hi,
                     "bootstrap_p": boot_p(d)})
    et = pd.DataFrame(rows)
    prs = []
    for a, b in itertools.combinations(EXPS, 2):
        d = boot[b] - boot[a]
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        prs.append({"pair": f"{SHORT[b]} − {SHORT[a]}", "diff": point[b] - point[a], "ci_low": lo,
                    "ci_high": hi, "bootstrap_p": boot_p(d)})
    pt = pd.DataFrame(prs)
    pt["p_holm"] = holm(pt["bootstrap_p"])
    save_csv(et.round(4), out, "cx_C2_test_effects.csv")
    save_csv(pt.round(4), out, "cx_C2_test_pairwise.csv")
    res["test"] = point
    log("  C2. Test, PR-AUC — эффекты (оценка [95% ДИ], p бутстрепа):")
    for _, r in et.iterrows():
        log(f"      {r['effect']:<30} {r['estimate']:+.4f} [{r['ci_low']:+.4f}…{r['ci_high']:+.4f}], p = {r['bootstrap_p']:.4f}")
    log("  C2. Попарные разности PR-AUC на test (поправка Холма):")
    for _, r in pt.iterrows():
        log(f"      {r['pair']:<6} {r['diff']:+.4f} [{r['ci_low']:+.4f}…{r['ci_high']:+.4f}], "
            f"p = {r['bootstrap_p']:.4f}, p(Холм) = {r['p_holm']:.4f}")
    # метрики при собственных порогах
    rows = []
    for e in EXPS:
        m = thr_metrics(y, E[e].p_test, E[e].thr)
        rows.append({"experiment": e, "threshold": E[e].thr, "pr_auc": point[e], **m})
    save_csv(pd.DataFrame(rows).round(4), out, "cx_C2_test_threshold_metrics.csv")

    # --- C3. PR-AUC по месяцам test ---
    dates = pd.to_datetime(z0["dates_test"], unit="s")
    months = dates.to_period("M")
    mrows = []
    for mth in months.unique():
        idx = np.asarray(months == mth)
        r = {"month": str(mth), "fraud": int(y[idx].sum())}
        r.update({e: ap(y[idx], E[e].p_test[idx]) for e in EXPS})
        mrows.append(r)
    mt = pd.DataFrame(mrows)
    mt["best"] = mt[EXPS].idxmax(axis=1)
    save_csv(mt.round(4), out, "cx_C3_test_monthly.csv")
    log("  C3. PR-AUC по месяцам test (среднее; лучший в месяцев): " + "; ".join(
        f"{e} {mt[e].mean():.3f} ({int((mt['best'] == e).sum())})" for e in EXPS))
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    xx = np.arange(len(mt))
    for e, mk in zip(EXPS, ("o", "s", "^", "D")):
        ax.plot(xx, mt[e], color=COLOR[e], lw=1.8, marker=mk, ms=4.5, mec="white", mew=0.8, label=LABEL[e])
    ax.set_xticks(xx)
    ax.set_xticklabels([f"{m[5:7]}.{m[:4]}" for m in mt["month"]], rotation=90, fontsize=8)
    ax.set_xlabel("Месяц тестового периода")
    ax.set_ylabel("PR-AUC за месяц")
    ax.yaxis.set_major_formatter(comma(1))
    ax.set_ylim(0, 1.0)
    ax.set_xlim(-0.6, len(mt) - 0.4)
    ax.legend(loc="lower left", ncol=2, fontsize=8)
    save_fig(fig, out, "fig_cx_test_monthly.png")

    # --- Рисунок: диаграмма взаимодействия факторов ---
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    for ax, (part, v, title) in zip(axes, (("val", res["val"], "Валидация (15 окон)"),
                                           ("test", res["test"], "Тестовая выборка"))):
        for sm, col, mk, lab in ((0, BLUE, "o", "без SMOTE"), (1, ORANGE, "s", "со SMOTENC 1:10")):
            a, b = (v["exp1"], v["exp2"]) if sm == 0 else (v["exp3"], v["exp4"])
            ax.plot([0, 1], [a, b], color=col, lw=2, marker=mk, ms=7, mec="white", mew=1, label=lab)
            for xi, val in ((0, a), (1, b)):
                ax.annotate(c3(val), (xi, val), xytext=(-30 if xi == 0 else 7, 5 if sm == 0 else -12),
                            textcoords="offset points", fontsize=8, color=INK)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["без FE", "с FE"])
        ax.set_xlim(-0.35, 1.35)
        ax.set_title(title, fontsize=10)
        ax.yaxis.set_major_formatter(comma(1))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("PR-AUC")
    lo = min(min(res["val"].values()), min(res["test"].values()))
    axes[0].set_ylim(max(0.0, np.floor((lo - 0.05) * 10) / 10), 1.0)
    axes[1].legend(loc="lower right", fontsize=8.5)
    save_fig(fig, out, "fig_cx_factorial.png")
    return res


# =============================================================================
# D. СЕГМЕНТЫ МОШЕННИЧЕСТВА
# =============================================================================

def section_d(E: dict, te: pd.DataFrame | None, out: Path) -> None:
    log("\n" + "=" * 78 + "\nD. АНАЛИЗ ПО СЕГМЕНТАМ МОШЕННИЧЕСТВА\n" + "=" * 78)
    # --- D1. Test ---
    if te is not None:
        z0 = E["exp1"].probs_main
        y = z0["y_test"].astype(np.int8)
        te_sec = te["date"].to_numpy().astype("datetime64[s]").astype(np.int64)
        if len(te) != len(y) or not np.array_equal(te["is_fraud"].to_numpy(np.int8), y) or \
                not np.array_equal(te_sec, z0["dates_test"].astype(np.int64)):
            log("  [ВНИМАНИЕ] порядок строк тестового датасета не совпадает с сохранёнными предсказаниями — "
                "сегменты на test пропущены")
        else:
            seg = segment(te["merchant_state"])
            rows = []
            for e in EXPS:
                p, thr = E[e].p_test, E[e].thr
                for s in SEGMENTS:
                    f = (y == 1) & (seg == s)
                    if not f.any():
                        continue
                    sub = (y == 0) | f
                    rows.append({"experiment": e, "segment": s, "fraud": int(f.sum()),
                                 "recall_thr": float((p[f] >= thr).mean()),
                                 "mean_p_fraud": float(p[f].mean()), "median_p_fraud": float(np.median(p[f])),
                                 "pr_auc_vs_all_legit": ap(y[sub], p[sub]),
                                 "fp_thr_legit_in_segment": int(((y == 0) & (seg == s) & (p >= thr)).sum())})
            st = pd.DataFrame(rows)
            save_csv(st.round(4), out, "cx_D1_test_segments.csv")
            log("  D1. Test по сегментам (доля найденного фрода при пороге; PR-AUC «фрод сегмента vs все легитимные»):")
            for _, r in st.iterrows():
                log(f"      {r['experiment']} {r['segment']:<14} фрод {r['fraud']:>5}: Recall {r['recall_thr']:.3f}, "
                    f"PR-AUC {r['pr_auc_vs_all_legit']:.3f}, медиана p {r['median_p_fraud']:.3f}, "
                    f"FP среди легитимных сегмента {r['fp_thr_legit_in_segment']}")
            fig, ax = plt.subplots(figsize=(6.5, 3.6))
            segs = [s for s in SEGMENTS if s in set(st["segment"])]
            x = np.arange(len(segs))
            wbar = 0.2
            for i, e in enumerate(EXPS):
                v = [st[(st.experiment == e) & (st.segment == s)]["recall_thr"].iloc[0] for s in segs]
                ax.bar(x + (i - 1.5) * wbar, v, wbar, color=COLOR[e], label=LABEL[e])
                for xi, vi in zip(x, v):
                    ax.text(xi + (i - 1.5) * wbar, vi + 0.015, f"{vi * 100:.0f}", ha="center", fontsize=7, color=INK)
            nf = {s: int(st[st.segment == s]["fraud"].iloc[0]) for s in segs}
            ax.set_xticks(x)
            ax.set_xticklabels([f"{s}\n(фрод: {nf[s]:,})".replace(",", " ") for s in segs], fontsize=9)
            ax.set_ylabel("Доля найденного фрода (Recall)")
            ax.set_ylim(0, 1.05)
            ax.yaxis.set_major_formatter(comma(1))
            ax.grid(axis="x", visible=False)
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=2, fontsize=8)
            save_fig(fig, out, "fig_cx_test_segments.png")

    # --- D2. Валидация (OOF из collect_oof.py) ---
    have = [e for e in EXPS if E[e].oof is not None]
    if len(have) < len(EXPS):
        log(f"  D2. Валидация по сегментам пропущена: нет <exp>_oof.npz для {sorted(set(EXPS) - set(have))} "
            f"(запустите collect_oof.py)")
        return
    rows, per_fold = [], []
    for e in EXPS:
        z = E[e].oof
        y, p, fold = z["oof_y"].astype(np.int8), z["oof_p"].astype(np.float64), z["oof_fold"]
        levels = np.r_[z["use_chip_levels"].astype(str), ["(пропуск)"]]
        codes = z["use_chip"].astype(np.int64)
        uc = levels[np.where(codes < 0, len(levels) - 1, codes)]
        thr, _ = best_f1_threshold(y, p)
        offline = np.isin(uc, ["Swipe Transaction", "Chip Transaction"])
        for s, mask in [(VAL_SEG_RU[v], uc == v) for v in VAL_SEGMENTS] + [("офлайн (полоса + чип)", offline)]:
            f = (y == 1) & mask
            sub = (y == 0) | f
            rows.append({"experiment": e, "segment": s, "fraud": int(f.sum()), "threshold": thr,
                         "recall_thr": float((p[f] >= thr).mean()) if f.any() else np.nan,
                         "pr_auc_vs_all_legit": ap(y[sub], p[sub])})
            for k in np.unique(fold):
                idx = fold == k
                ff = f & idx
                per_fold.append({"experiment": e, "segment": s, "fold": int(k), "fraud": int(ff.sum()),
                                 "recall_thr": float((p[ff] >= thr).mean()) if ff.sum() >= 10 else np.nan,
                                 "pr_auc_vs_all_legit": ap(y[(sub) & idx], p[(sub) & idx]) if ff.sum() >= 10 else np.nan})
    vt, vf = pd.DataFrame(rows), pd.DataFrame(per_fold)
    save_csv(vt.round(4), out, "cx_D2_validation_segments.csv")
    save_csv(vf.round(4), out, "cx_D2_validation_segments_folds.csv")
    log("  D2. Валидация (OOF, все 15 окон) по способу проведения мошеннической операции:")
    for _, r in vt.iterrows():
        log(f"      {r['experiment']} {r['segment']:<22} фрод {r['fraud']:>5}: Recall {r['recall_thr']:.3f}, "
            f"PR-AUC {r['pr_auc_vs_all_legit']:.3f}")
    for a, b in (("exp1", "exp3"), ("exp2", "exp4")):
        for s in ("онлайн", "офлайн (полоса + чип)"):
            for m in ("recall_thr", "pr_auc_vs_all_legit"):
                xa = vf[(vf.experiment == a) & (vf.segment == s)].set_index("fold")[m]
                xb = vf[(vf.experiment == b) & (vf.segment == s)].set_index("fold")[m]
                j = xa.dropna().index.intersection(xb.dropna().index)
                if len(j) >= 5:
                    d = xb[j] - xa[j]
                    log(f"      {b} − {a}, {s}, {m}: {d.mean():+.4f} (окон {len(j)}, лучше в {(d > 0).sum()}), "
                        f"p = {wilcox_p(xb[j], xa[j]):.4f}")
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    segs = [VAL_SEG_RU[v] for v in VAL_SEGMENTS]
    x = np.arange(len(segs))
    for i, e in enumerate(EXPS):
        v = [vt[(vt.experiment == e) & (vt.segment == s)]["recall_thr"].iloc[0] for s in segs]
        ax.bar(x + (i - 1.5) * 0.2, v, 0.2, color=COLOR[e], label=LABEL[e])
        for xi, vi in zip(x, v):
            ax.text(xi + (i - 1.5) * 0.2, vi + 0.015, f"{vi * 100:.0f}", ha="center", fontsize=7, color=INK)
    nf = {s: int(vt[vt.segment == s]["fraud"].iloc[0]) for s in segs}
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}\n(фрод: {nf[s]:,})".replace(",", " ") for s in segs], fontsize=9)
    ax.set_ylabel("Доля найденного фрода (Recall)")
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(comma(1))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=2, fontsize=8)
    save_fig(fig, out, "fig_cx_validation_segments.png")


# =============================================================================
# E. ЭФФЕКТ ПОДБОРА ГИПЕРПАРАМЕТРОВ
# =============================================================================

def spw_of(x: Exp, which: str) -> float:
    t = x.trials
    fixed = (x.settings.get("default_params") or {}).get("scale_pos_weight")
    if t is None or "params_scale_pos_weight" not in t:
        return float(fixed) if isinstance(fixed, (int, float)) else float(x.params.get("scale_pos_weight", np.nan))
    if which == "default":
        return float(t.loc[t["number"] == 0, "params_scale_pos_weight"].iloc[0])
    return float(x.params.get("scale_pos_weight", np.nan))


def section_e(E: dict, out: Path, B: int, seed: int) -> None:
    log("\n" + "=" * 78 + "\nE. ЭФФЕКТ ПОДБОРА ГИПЕРПАРАМЕТРОВ (OPTUNA)\n" + "=" * 78)
    rows, traj = [], {}
    for e, x in E.items():
        r = {"experiment": e}
        t = x.trials
        if t is not None:
            c = t[t["state"] == "COMPLETE"]
            v0 = float(t.loc[t["number"] == 0, "value"].iloc[0])
            r.update({"trial0_cv": v0, "best_cv": c["value"].max(), "best_trial": int(c.loc[c["value"].idxmax(), "number"]),
                      "n_complete": len(c), "n_pruned": int((t["state"] == "PRUNED").sum()),
                      "n_better_than_trial0": int((c["value"] > v0).sum()),
                      "top10_min": c["value"].nlargest(10).min(), "top10_max": c["value"].max()})
            try:
                st = pd.to_datetime(t["datetime_start"]).min()
                en = pd.to_datetime(t["datetime_complete"]).max()
                r["hpo_minutes"] = (en - st).total_seconds() / 60
            except Exception:
                r["hpo_minutes"] = np.nan
            tt = t.sort_values("number")
            best = tt["value"].where(tt["state"] == "COMPLETE").cummax().ffill()
            traj[e] = (tt["number"].to_numpy(), best.to_numpy() - v0)
        r["spw_default"], r["spw_tuned"] = spw_of(x, "default"), spw_of(x, "tuned")
        if x.cv_folds is not None and {"default", "tuned"} <= set(x.cv_folds["variant"]):
            cf = x.cv_folds.pivot(index="fold", columns="variant", values="pr_auc").dropna()
            d = cf["tuned"] - cf["default"]
            r.update({"val_default": cf["default"].mean(), "val_tuned": cf["tuned"].mean(), "val_diff": d.mean(),
                      "val_folds_better": int((d > 0).sum()), "val_wilcoxon_p": wilcox_p(cf["tuned"], cf["default"])})
        z = x.probs_full
        if z is not None and {"default_full", "tuned_full"} <= set(z):
            y = z["y_test"].astype(np.int8)
            fd, ft = FastAP(y, z["default_full"].astype(np.float64)), FastAP(y, z["tuned_full"].astype(np.float64))
            rng = np.random.default_rng(seed)
            dd = np.array([ft.score(w) - fd.score(w) for w in
                           (rng.poisson(1.0, len(y)).astype(np.float32) for _ in range(B))])
            lo, hi = np.nanpercentile(dd, [2.5, 97.5])
            r.update({"test_default": fd.score(), "test_tuned": ft.score(), "test_diff": ft.score() - fd.score(),
                      "test_diff_ci_low": lo, "test_diff_ci_high": hi, "test_bootstrap_p": boot_p(dd)})
        for v in ("default_window", "tuned_window"):
            if z is not None and v in z:
                r[f"test_{v}"] = ap(z["y_test"].astype(np.int8), z[v].astype(np.float64))
        rows.append(r)
    et = pd.DataFrame(rows)
    save_csv(et.round(4), out, "cx_E_optuna_effect.csv")
    for _, r in et.iterrows():
        log(f"  {r['experiment']}: попытка 0 {r.get('trial0_cv', np.nan):.4f} -> лучшая {r.get('best_cv', np.nan):.4f} "
            f"(попытка {r.get('best_trial', -1)}); завершено {r.get('n_complete', 0)}, остановлено {r.get('n_pruned', 0)}, "
            f"лучше попытки 0: {r.get('n_better_than_trial0', 0)}; топ-10 {r.get('top10_min', np.nan):.4f}–"
            f"{r.get('top10_max', np.nan):.4f}; подбор {r.get('hpo_minutes', np.nan):.0f} мин; "
            f"scale_pos_weight {r['spw_default']:.2f} -> {r['spw_tuned']:.2f}")
        if "val_diff" in r and r["val_diff"] == r["val_diff"]:
            log(f"       валидация: {r['val_default']:.4f} -> {r['val_tuned']:.4f} ({r['val_diff']:+.4f}, "
                f"лучше в {r['val_folds_better']} из 15, p = {r['val_wilcoxon_p']:.4f})")
        if "test_diff" in r and r["test_diff"] == r["test_diff"]:
            log(f"       test: {r['test_default']:.4f} -> {r['test_tuned']:.4f} ({r['test_diff']:+.4f} "
                f"[{r['test_diff_ci_low']:+.4f}…{r['test_diff_ci_high']:+.4f}], p = {r['test_bootstrap_p']:.4f})")
    if traj:
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        for e, (n, v) in traj.items():
            ax.step(n, v, where="post", color=COLOR[e], lw=2, label=LABEL[e])
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xlabel("Номер попытки Optuna")
        ax.set_ylabel("Прирост лучшего PR-AUC\nотносительно попытки 0")
        ax.yaxis.set_major_formatter(comma(2))
        ax.legend(loc="lower right", fontsize=8.5)
        save_fig(fig, out, "fig_cx_optuna_progress.png")


# =============================================================================
# F. КОНФИГУРАЦИИ И ПОРОГИ
# =============================================================================

PARAMS = ["n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree", "min_child_weight",
          "reg_lambda", "gamma", "max_cat_threshold", "scale_pos_weight"]


def fanova(x: Exp) -> dict:
    import optuna
    from optuna.distributions import FloatDistribution, IntDistribution
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t = x.trials[x.trials["state"] == "COMPLETE"]
    spw_hi = float(x.settings.get("scale_pos_weight_max", 1000.0))
    space = {"n_estimators": IntDistribution(100, 500, step=50), "max_depth": IntDistribution(3, 10),
             "learning_rate": FloatDistribution(0.02, 0.3, log=True), "subsample": FloatDistribution(0.5, 1.0),
             "colsample_bytree": FloatDistribution(0.4, 1.0),
             "min_child_weight": FloatDistribution(1.0, 50.0, log=True),
             "reg_lambda": FloatDistribution(1e-2, 10.0, log=True), "gamma": FloatDistribution(0.0, 5.0),
             "max_cat_threshold": IntDistribution(4, 64, log=True)}
    if "params_scale_pos_weight" in t:
        hi = max(spw_hi, float(t["params_scale_pos_weight"].max())) * (1 + 1e-9)
        space["scale_pos_weight"] = FloatDistribution(1.0, hi, log=True)
    names = [k for k in space if f"params_{k}" in t]
    trials = []
    for _, r in t.iterrows():
        params = {k: (int(r[f"params_{k}"]) if isinstance(space[k], IntDistribution) else float(r[f"params_{k}"]))
                  for k in names}
        trials.append(optuna.trial.create_trial(params=params, distributions={k: space[k] for k in names},
                                                value=float(r["value"])))
    study = optuna.create_study(direction="maximize")
    study.add_trials(trials)
    return optuna.importance.get_param_importances(
        study, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=42))


def section_f(E: dict, out: Path) -> None:
    log("\n" + "=" * 78 + "\nF. РАЗЛИЧИЯ КОНФИГУРАЦИЙ И ПОРОГОВ КЛАССИФИКАЦИИ\n" + "=" * 78)
    # F1. Лучшие конфигурации и разброс параметров среди 10 лучших попыток
    rows = []
    for e, x in E.items():
        r = {"experiment": e, **{k: x.params.get(k, np.nan) for k in PARAMS}}
        rows.append(r)
        if x.trials is not None:
            top = x.trials[x.trials["state"] == "COMPLETE"].nlargest(10, "value")
            rows.append({"experiment": f"{e} топ-10 мин", **{k: top[f"params_{k}"].min() for k in PARAMS
                                                             if f"params_{k}" in top}})
            rows.append({"experiment": f"{e} топ-10 макс", **{k: top[f"params_{k}"].max() for k in PARAMS
                                                              if f"params_{k}" in top}})
    pt = pd.DataFrame(rows)
    save_csv(pt.round(4), out, "cx_F1_configs.csv")
    log("  F1. Лучшие конфигурации (диапазон среди 10 лучших попыток — в cx_F1_configs.csv):")
    for e, x in E.items():
        log(f"      {e}: " + ", ".join(f"{k}={x.params[k]:.4g}" if isinstance(x.params.get(k), float)
                                       else f"{k}={x.params.get(k)}" for k in PARAMS if k in x.params))

    # F2. Важность гиперпараметров (fANOVA по попыткам Optuna)
    imp = []
    for e, x in E.items():
        if x.trials is None:
            continue
        try:
            for k, v in fanova(x).items():
                imp.append({"experiment": e, "param": k, "importance": v})
        except Exception as ex:   # optuna не установлен или мало попыток
            log(f"  F2. fANOVA для {e} не рассчитана: {type(ex).__name__}: {ex}")
    if imp:
        it = pd.DataFrame(imp)
        save_csv(it.round(4), out, "cx_F2_param_importance.csv")
        log("  F2. Важность гиперпараметров (fANOVA, доля объяснённой дисперсии PR-AUC), топ-3:")
        for e in EXPS:
            s = it[it.experiment == e].nlargest(3, "importance")
            if len(s):
                log(f"      {e}: " + ", ".join(f"{r.param} {r.importance:.2f}" for r in s.itertuples()))

    # F3. Пороги и калибровка: сдвиг вероятностей из-за перевзвешивания / SMOTE
    rows = []
    for e, x in E.items():
        y, p = x.probs_main["y_test"].astype(np.int8), x.p_test
        st = x.settings
        n_f = (st.get("n_fraud") or {}).get("train", np.nan)
        n_r = (st.get("n_rows") or {}).get("train", np.nan)
        ratio = (st.get("default_params") or {}).get("smote_ratio")
        spw = float(x.params.get("scale_pos_weight", 1.0))
        k = spw
        if ratio:
            k *= float(ratio) / (n_f / (n_r - n_f))      # SMOTE: шансы фрода в обучении ×k
        pc = p / (p + (1 - p) * k)                         # поправка на априорную вероятность
        thr = x.thr
        rows.append({"experiment": e, "threshold": thr, "odds_multiplier_k": k,
                     "threshold_corrected": thr / (thr + (1 - thr) * k),
                     "prevalence_test": y.mean(), "mean_p": p.mean(), "mean_p_corrected": pc.mean(),
                     "median_p_fraud": float(np.median(p[y == 1])), "median_p_legit": float(np.median(p[y == 0])),
                     "share_legit_p_ge_0.5": float((p[y == 0] >= 0.5).mean()),
                     "brier": float(np.mean((p - y) ** 2)), "brier_corrected": float(np.mean((pc - y) ** 2))})
    ct = pd.DataFrame(rows)
    save_csv(ct, out, "cx_F3_thresholds_calibration.csv")
    log("  F3. Пороги и сдвиг вероятностей (k — во сколько раз шансы фрода в обучении выше реальных):")
    for _, r in ct.iterrows():
        log(f"      {r['experiment']}: порог {r['threshold']:.4f}, k = {r['odds_multiplier_k']:.1f}, порог после поправки "
            f"{r['threshold_corrected']:.4f} | средняя p на test {r['mean_p']:.4f} (после поправки "
            f"{r['mean_p_corrected']:.4f}) при доле фрода {r['prevalence_test']:.4f}; медиана p: фрод "
            f"{r['median_p_fraud']:.3f}, легитимные {r['median_p_legit']:.5f}; Brier {r['brier']:.5f} -> "
            f"{r['brier_corrected']:.5f}")
    # Рисунок: распределения оценок на test
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), sharex=True)
    rng = np.random.default_rng(0)
    bins = np.linspace(-6, 0, 61)
    for ax, e in zip(axes.ravel(), EXPS):
        x = E[e]
        y, p = x.probs_main["y_test"].astype(np.int8), np.clip(x.p_test, 1e-6, 1)
        leg = np.flatnonzero(y == 0)
        leg = rng.choice(leg, min(len(leg), 300_000), replace=False)
        ax.hist(np.log10(p[leg]), bins=bins, density=True, color=BLUE, alpha=0.6, label="легитимные")
        ax.hist(np.log10(p[y == 1]), bins=bins, density=True, color=ORANGE, alpha=0.6, label="мошеннические")
        ax.axvline(np.log10(x.thr), color=INK, lw=1.2, ls="--")
        ax.text(np.log10(x.thr) - 0.1, ax.get_ylim()[1] * 0.85, f"порог\n{c3(x.thr)}", ha="right", fontsize=7.5)
        ax.set_title(LABEL[e], fontsize=9.5)
        ax.grid(axis="x", visible=False)
    for ax in axes[1]:
        ax.set_xticks(range(-6, 1))
        ax.set_xticklabels(["10⁻⁶", "10⁻⁵", "10⁻⁴", "0,001", "0,01", "0,1", "1"], fontsize=8)
    fig.supxlabel("Оценка вероятности мошенничества на тестовой выборке (логарифмическая шкала)", fontsize=9.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("Плотность")
    axes[0, 0].legend(loc="upper left", fontsize=8)
    save_fig(fig, out, "fig_cx_score_distributions.png")


# =============================================================================
# ТОЧКА ВХОДА
# =============================================================================

def main():
    ap_ = argparse.ArgumentParser(description="Комплексный анализ результатов экспериментов 1–4")
    ap_.add_argument("--result-dir", default=None, help="папка результатов (по умолчанию RESULT_DIR из config)")
    ap_.add_argument("--fe-data-dir", default=None,
                     help="папка датасета с FE (по умолчанию <родитель RESULT_DIR>/dataset_v3_fe)")
    ap_.add_argument("--bootstrap", type=int, default=1000, help="повторов парного бутстрепа на test")
    ap_.add_argument("--seed", type=int, default=42)
    ap_.add_argument("--skip-eda", action="store_true", help="не читать датасет (без разделов B и D1)")
    args = ap_.parse_args()

    if args.result_dir:
        root = Path(args.result_dir)
    else:
        from config import RESULT_DIR
        root = Path(RESULT_DIR)
    out = root / f"complex_{DATASET_VERSION}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log("=" * 78 + "\n  КОМПЛЕКСНЫЙ АНАЛИЗ РЕЗУЛЬТАТОВ ЭКСПЕРИМЕНТОВ 1–4\n" + "=" * 78)
    E = {}
    for e in EXPS:
        E[e] = Exp(root, e)
        x = E[e]
        log(f"[DATA] {e}: {x.dir} | полный прогон: {'да' if x.full is not None else 'нет'} | "
            f"OOF: {'да' if x.oof is not None else 'нет'}")

    section_a(E, out)
    tr = te = None
    if not args.skip_eda:
        d = Path(args.fe_data_dir) if args.fe_data_dir else root.parent / f"dataset_{DATASET_VERSION}_fe"
        log(f"[DATA] датасет с FE: {d}")
        tr, te = read_split(d, "train"), read_split(d, "test")
        section_b(tr, te, out)
    section_c(E, out, args.bootstrap, args.seed)
    section_d(E, te, out)
    section_e(E, out, args.bootstrap, args.seed)
    section_f(E, out)
    log(f"\n[INFO] Результаты: {out}  [всего {(time.time() - t0) / 60:.1f} мин]")
    log.save(out / "complex_report.txt")


if __name__ == "__main__":
    main()