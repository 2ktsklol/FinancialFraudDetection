"""
Разведочный анализ данных (EDA) для задачи обнаружения фрода.
Датасет: Financial Transactions Dataset: Analytics
Источник: https://www.kaggle.com/datasets/computingvictor/transactions-fraud-datasets

Выполняется на сырых данных (до предобработки) на объединённом датасете:
    transactions_data.csv + users_data.csv + cards_data.csv + mcc_codes.json + train_fraud_labels.json

Область анализа (методология):
    full  - описание датасета целиком и сравнение train/test (решения о признаках не принимаются);
    train - анализ, на котором строятся гипотезы и решения для инженерии признаков (2010-2017);
    test  - тот же анализ на тестовой выборке; запускается ТОЛЬКО ПОСЛЕ обучения моделей
            и служит для объяснения расхождений train и test, а не для выбора признаков.

Запуск:
    python eda_analysis.py                    # full-шаги и train-шаги (test не запускается)
    python eda_analysis.py train              # только область train
    python eda_analysis.py train 19 20        # в области train только шаги 19 и 20
    python eda_analysis.py train 9 24         # корреляции (r_pb, r_rb, VIF) и PCA/UMAP/t-SNE
    python eda_analysis.py train 6 10         # суммы и время суток / дни недели (графики + csv)
    python eda_analysis.py test               # после обучения моделей (шаг 24 в test не выполняется)

Шаг 24 требует scikit-learn и umap-learn (pip install scikit-learn umap-learn).

Результаты сохраняются в eda_output/<область>/ (full, train, test).
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.dates as mdates
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
import seaborn as sns
import json
from pathlib import Path

from config import TRANSACTIONS_PATH, LABELS_PATH, EDA_OUTPUT_PATH, CARDS_PATH, MCC_PATH, USERS_PATH

# =============================================================================
# КОНФИГУРАЦИЯ
# =============================================================================

TRANSACTIONS_PATH = TRANSACTIONS_PATH
USERS_PATH        = USERS_PATH
CARDS_PATH        = CARDS_PATH
MCC_PATH          = MCC_PATH
LABELS_PATH       = LABELS_PATH
# Базовая папка результатов; фактическая папка шага = BASE_OUTPUT_DIR / <область>.
# OUTPUT_DIR переопределяется функцией set_scope() перед запуском каждой области.
BASE_OUTPUT_DIR   = Path(EDA_OUTPUT_PATH)
OUTPUT_DIR        = BASE_OUTPUT_DIR

BASE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Единый стиль графиков
plt.rcParams.update({
    "figure.dpi":      150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size":       11,
})
PALETTE = {"legitimate": "#4C72B0", "fraud": "#DD8452"}

# Цвета для способов оплаты (согласованы с категориями use_chip в датасете)
PAYMENT_PALETTE = {
    "Chip Transaction":   "#55A868",
    "Swipe Transaction":  "#4C72B0",
    "Online Transaction": "#DD8452",
}

# Дата EMV liability shift в США (переход ответственности за фрод по картам
# без чипа на сторону, не перешедшую на чиповые терминалы). Используется
# только как справочная вертикальная линия на графике, не как часть
# препроцессинга или признаков.
EMV_SHIFT_DATE = pd.Timestamp("2015-10-01")

# Денежные столбцы пользователей и карт, которые в сыром виде хранятся строками
# вида "$12345". Для них создаются числовые копии с суффиксом _num
# (по аналогии с amount -> amount_num); исходные строковые столбцы сохраняются.
USER_MONEY_COLS = ["user_per_capita_income", "user_yearly_income", "user_total_debt"]
CARD_MONEY_COLS = ["card_credit_limit"]

# Категории с n меньше этого порога НЕ скрываются с графика fraud rate по
# категориям, а помечаются звёздочкой (их доверительный интервал шире).
# Скрывать по n нельзя: именно в малых категориях могут быть самые сильные
# сигналы (например, Cruise Lines: n=276, из них 165 фрод, 59.8%), а
# неопределённость уже показана доверительным интервалом.
SMALL_N_MARK = 300

# Минимум транзакций в категории для графика ДОЛИ ТРАФИКА по месяцам
# (mcc_risk_over_time): при ~2 транзакциях в месяц месячная доля — чистый шум.
# Это ограничение именно для помесячной динамики, не для оценки fraud rate.
MIN_N_FOR_MONTHLY_SHARE = 300


# =============================================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# =============================================================================

def money_to_float(s: pd.Series) -> pd.Series:
    """'$1,234.50' / '$-77.00' -> float. Пропуски остаются NaN."""
    return s.astype(str).str.replace(r"[\$,]", "", regex=True).astype(float)


def wilson_ci(k, n, z: float = 1.96):
    """
    95% доверительный интервал Уилсона для доли k/n.
    Векторизован: k и n могут быть числами или массивами/Series.
    Возвращает (нижняя граница, верхняя граница) в долях (не в процентах).
    """
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    p = k / n
    denom = 1 + z**2 / n
    center = p + z**2 / (2 * n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return (center - half) / denom, (center + half) / denom


# =============================================================================
# 1. ЗАГРУЗКА И ОБЪЕДИНЕНИЕ ДАННЫХ
# =============================================================================

def _unique_mcc_labels(mcc: pd.Series, mcc_codes: dict) -> pd.Series:
    """
    Название MCC-категории, уникальное для каждого кода.

    В справочнике несколько кодов могут иметь одно и то же описание (например,
    3722 и 4112 - «Passenger Railways»). Если группировать по описанию, две
    категории сливаются в одну и вместо 109 кодов получается 108 групп. Чтобы все
    таблицы и графики считались по 109 категориям, к повторяющимся описаниям
    добавляется код: «Passenger Railways (3722)».
    """
    codes = pd.Series(mcc.unique(), dtype=object)
    desc = codes.map(lambda c: mcc_codes.get(c, "Unknown")).astype(object)
    dup = desc.duplicated(keep=False)
    labels = desc.where(~dup, desc + " (" + codes + ")")
    if dup.any():
        pairs = sorted(set(f"{d}: {', '.join(sorted(codes[desc == d]))}" for d in desc[dup]))
        print(f"  [INFO] Одинаковое описание у нескольких кодов MCC, к названию добавлен код: {pairs}")
    return mcc.map(dict(zip(codes, labels)))


def load_and_merge() -> pd.DataFrame:
    """
    Загружает все файлы датасета и объединяет их в один DataFrame.
    Предобработка (кодирование, масштабирование и т.д.) НЕ выполняется.
    """
    print("[STEP 1] Загрузка файлов...")

    transactions = pd.read_csv(TRANSACTIONS_PATH)
    users        = pd.read_csv(USERS_PATH)
    cards        = pd.read_csv(CARDS_PATH)

    with open(MCC_PATH, "r") as f:
        mcc_codes = json.load(f)

    with open(LABELS_PATH, "r") as f:
        labels_raw = json.load(f)

    # --- Метки фрода ---
    labels = pd.Series(
        {int(k): 1 if v.strip().lower() == "yes" else 0
         for k, v in labels_raw["target"].items()},
        name="is_fraud"
    ).rename_axis("id").reset_index()

    # --- MCC расшифровка ---
    transactions["mcc"] = transactions["mcc"].astype(str)
    transactions["mcc_description"] = _unique_mcc_labels(transactions["mcc"], mcc_codes)

    # --- Переименование id-столбцов перед JOIN ---
    users = users.rename(columns={"id": "client_id"})
    users.columns = ["client_id"] + [f"user_{c}" for c in users.columns[1:]]

    cards = cards.rename(columns={"id": "card_id", "client_id": "card_client_id"})
    cards.columns = ["card_id", "card_client_id"] + [f"card_{c}" for c in cards.columns[2:]]

    # --- Числовые копии денежных столбцов (*_num) ---
    # Чистим до JOIN: в users всего ~2000 строк, в cards ~6000, поэтому это
    # на порядки быстрее, чем парсить строки в 8.9 млн строк после слияния.
    for col in USER_MONEY_COLS:
        users[f"{col}_num"] = money_to_float(users[col])
    for col in CARD_MONEY_COLS:
        cards[f"{col}_num"] = money_to_float(cards[col])

    # --- JOIN ---
    df = (
        transactions
        .merge(labels,  on="id",      how="inner")
        .merge(users,   on="client_id", how="left")
        .merge(cards,   on="card_id",   how="left")
    )

    # --- Очистка amount: убираем $ и запятые для числового анализа ---
    df["amount_num"] = money_to_float(df["amount"])

    # --- Парсинг даты ---
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # --- Сортировка по времени ---
    df = df.sort_values("date").reset_index(drop=True)

    print(f"[INFO] Итоговый датасет: {df.shape[0]} строк, {df.shape[1]} столбцов")
    print(f"[INFO] Фрод: {df['is_fraud'].sum()} ({df['is_fraud'].mean()*100:.3f}%)")

    return df


# =============================================================================
# 2. БАЗОВАЯ ИНФОРМАЦИЯ
# =============================================================================

def basic_info(df: pd.DataFrame) -> None:
    """Типы признаков, мощность и описательная статистика."""
    print("\n[STEP 2] Базовая информация...")

    # --- Типы признаков ---
    dtypes_df = pd.DataFrame({
        "dtype":    df.dtypes.astype(str),
        "n_unique": df.nunique(),
        "example":  df.iloc[0],
    })
    dtypes_df.to_csv(OUTPUT_DIR / "feature_types.csv")
    print(f"  Сохранено: feature_types.csv")

    # --- Мощность категориальных признаков ---
    cat_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
    card_rows = []
    for col in cat_cols:
        top = df[col].value_counts().iloc[0] if df[col].nunique() > 0 else None
        card_rows.append({
            "column":    col,
            "n_unique":  df[col].nunique(),
            "top_value": df[col].value_counts().index[0] if df[col].nunique() > 0 else None,
            "top_freq":  top,
        })
    cardinality_df = pd.DataFrame(card_rows).sort_values("n_unique", ascending=False)
    cardinality_df.to_csv(OUTPUT_DIR / "cardinality_table.csv", index=False)
    print(f"  Сохранено: cardinality_table.csv")

    # --- Описательная статистика числовых признаков ---
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    summary = df[num_cols].describe().T
    summary.to_csv(OUTPUT_DIR / "summary_stats.csv")
    print(f"  Сохранено: summary_stats.csv")


# =============================================================================
# 3. ПРОПУЩЕННЫЕ ЗНАЧЕНИЯ
# =============================================================================

def missing_values(df: pd.DataFrame) -> None:
    """Визуализация пропущенных значений."""
    print("\n[STEP 3] Пропущенные значения...")

    missing = (df.isnull().mean() * 100).sort_values(ascending=False)
    missing = missing[missing > 0]

    missing.to_csv(OUTPUT_DIR / "missing_values.csv", header=["missing_pct"])

    if missing.empty:
        print("  Пропущенных значений не обнаружено.")
        return

    fig, ax = plt.subplots(figsize=(9, max(3, len(missing) * 0.5)))
    bars = ax.barh(missing.index, missing.values, color="#4C72B0")
    ax.bar_label(bars, fmt="%.1f%%", padding=4)
    ax.set_xlabel("Доля пропущенных значений (%)")
    ax.set_title("Пропущенные значения по столбцам")
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "missing_values.png")
    plt.close()
    print(f"  Сохранено: missing_values.png, missing_values.csv")


# =============================================================================
# 4. ДИСБАЛАНС КЛАССОВ
# =============================================================================

def class_balance(df: pd.DataFrame) -> None:
    """Распределение классов и доля фрода с доверительным интервалом."""
    print("\n[STEP 4] Дисбаланс классов...")

    n       = len(df)
    n_fraud = df["is_fraud"].sum()
    p       = n_fraud / n
    # 95% доверительный интервал Уилсона
    ci_lo, ci_hi = (float(x) for x in wilson_ci(n_fraud, n))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Абсолютные количества
    counts = df["is_fraud"].value_counts().sort_index()
    labels_names = ["Legitimate", "Fraud"]
    colors = [PALETTE["legitimate"], PALETTE["fraud"]]
    bars = axes[0].bar(labels_names, [counts.get(0, 0), counts.get(1, 0)], color=colors)
    axes[0].bar_label(bars, fmt="{:,.0f}", padding=4)
    axes[0].set_title("Transaction counts")
    axes[0].set_ylabel("Count")
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    # Доля фрода с CI
    axes[1].bar(["Fraud rate"], [p * 100], color=PALETTE["fraud"],
                yerr=[[(p - ci_lo) * 100], [(ci_hi - p) * 100]], capsize=8, error_kw={"linewidth": 2})
    axes[1].set_title(f"Fraud rate = {p*100:.3f}%\n95% CI [{ci_lo*100:.3f}%, {ci_hi*100:.3f}%]")
    axes[1].set_ylabel("Fraud rate (%)")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "class_balance.png")
    plt.close()
    print(f"  Сохранено: class_balance.png")


# =============================================================================
# 5. ДИНАМИКА ФРОДА ВО ВРЕМЕНИ
# =============================================================================

def fraud_over_time(df: pd.DataFrame) -> None:
    """Ежемесячный уровень и количество фрода."""
    print("\n[STEP 5] Динамика фрода во времени...")

    df_time = df.copy()
    df_time["month"] = df_time["date"].dt.to_period("M")

    monthly = df_time.groupby("month").agg(
        total=("is_fraud", "count"),
        fraud=("is_fraud", "sum")
    )
    monthly["fraud_rate"] = monthly["fraud"] / monthly["total"] * 100
    monthly.index = monthly.index.to_timestamp()

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    axes[0].plot(monthly.index, monthly["fraud_rate"], color=PALETTE["fraud"], linewidth=1.5)
    axes[0].fill_between(monthly.index, monthly["fraud_rate"], alpha=0.3, color=PALETTE["fraud"])
    axes[0].set_title("Monthly fraud rate")
    axes[0].set_ylabel("Fraud rate (%)")

    axes[1].bar(monthly.index, monthly["fraud"], color=PALETTE["legitimate"], width=20)
    axes[1].set_title("Monthly fraud count")
    axes[1].set_ylabel("Fraud count")
    axes[1].set_xlabel("Date")

    _mark_split(axes, monthly.index)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fraud_over_time.png")
    plt.close()

    # Сохраняем таблицу — переиспользуется в payment_method_over_time()
    # для сопоставления fraud rate с динамикой способа оплаты.
    monthly.to_csv(OUTPUT_DIR / "fraud_over_time.csv")

    print(f"  Сохранено: fraud_over_time.png, fraud_over_time.csv")


# =============================================================================
# 6. РАСПРЕДЕЛЕНИЕ СУММЫ ТРАНЗАКЦИЙ
# =============================================================================

# Диапазоны сумм для таблицы уровня фрода (правая граница включена): (0; 1], (1; 5], ...
# Первая группа - суммы <= 0 (возвраты и нулевые операции).
AMOUNT_BUCKET_EDGES = [0, 1, 5, 10, 25, 50, 100, 200, 500, 1000]
AMOUNT_QUANTILES = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
AMOUNT_HIST_BINS = 60


def _amount_bucket_labels(edges) -> list:
    labels = ["≤ 0 (возвраты и нулевые)"]
    labels += [f"{a:g}–{b:g} $" for a, b in zip(edges[:-1], edges[1:])]
    labels.append(f"> {edges[-1]:g} $")
    return labels


def amount_distribution(df: pd.DataFrame) -> None:
    """
    Распределение суммы транзакций по классам.

    Левая панель: распределение положительных сумм на логарифмической оси. Высота
    столбца - ДОЛЯ операций класса (в %), попавших в интервал, а не плотность.
    Плотность (density=True) на логарифмических интервалах делится на ширину
    интервала в долларах: узкие интервалы у малых сумм получают завышенную высоту,
    и график визуально преувеличивает долю микросумм. Доля операций такого
    искажения не даёт: сумма высот столбцов класса равна 100%.

    Правая панель: уровень фрода по диапазонам сумм, включая суммы <= 0
    (возвраты и нулевые операции, которые на логарифмической оси не видны).

    Таблицы:
      amount_quantiles.csv      - квантили, среднее, доля сумм <= 0 по классам;
      amount_fraud_by_bucket.csv - уровень фрода и доли по диапазонам сумм;
      amount_hist_bins.csv      - данные левой панели (для проверки графика).
    """
    print("\n[STEP 6] Распределение суммы транзакций...")

    a = df["amount_num"].to_numpy(dtype=float)
    y = df["is_fraud"].to_numpy().astype(int)
    ok = np.isfinite(a)
    a, y = a[ok], y[ok]
    groups = {"легитимные": y == 0, "фрод": y == 1, "все": np.ones(len(y), dtype=bool)}

    # --- 1. Квантили и доля сумм <= 0 ---
    q_rows = []
    for name, mask in groups.items():
        v = a[mask]
        pos = v[v > 0]
        row = {"class": name, "n": int(len(v)),
               "n_negative": int((v < 0).sum()), "n_zero": int((v == 0).sum()),
               "share_nonpositive_pct": float((v <= 0).mean() * 100) if len(v) else np.nan,
               "mean": float(v.mean()) if len(v) else np.nan,
               "std": float(v.std()) if len(v) else np.nan,
               "min": float(v.min()) if len(v) else np.nan}
        if len(v):
            for p, val in zip(AMOUNT_QUANTILES, np.quantile(v, AMOUNT_QUANTILES)):
                row[f"q{int(round(p * 100)):02d}"] = float(val)
        row["max"] = float(v.max()) if len(v) else np.nan
        row["median_positive"] = float(np.median(pos)) if len(pos) else np.nan
        row["mean_positive"] = float(pos.mean()) if len(pos) else np.nan
        q_rows.append(row)
    quant = pd.DataFrame(q_rows)
    quant.to_csv(OUTPUT_DIR / "amount_quantiles.csv", index=False)

    ql = quant.set_index("class")
    print(f"  Медиана суммы: легитимные {ql.loc['легитимные', 'q50']:.2f} $, фрод {ql.loc['фрод', 'q50']:.2f} $; "
          f"среднее: {ql.loc['легитимные', 'mean']:.2f} $ и {ql.loc['фрод', 'mean']:.2f} $")
    print(f"  Квартили (25% / 75%): легитимные {ql.loc['легитимные', 'q25']:.2f} / {ql.loc['легитимные', 'q75']:.2f} $, "
          f"фрод {ql.loc['фрод', 'q25']:.2f} / {ql.loc['фрод', 'q75']:.2f} $")
    for name in ("легитимные", "фрод"):
        r = ql.loc[name]
        print(f"  Сумма <= 0 у класса «{name}»: {int(r['n_negative'] + r['n_zero']):,} "
              f"({r['share_nonpositive_pct']:.2f}%; отрицательных {int(r['n_negative']):,}, нулевых {int(r['n_zero']):,})")

    # --- 2. Уровень фрода по диапазонам сумм ---
    edges = AMOUNT_BUCKET_EDGES
    labels = _amount_bucket_labels(edges)
    bucket = np.digitize(a, edges, right=True)          # 0: <= 0, 1: (0; 1], ..., len(edges): > последней
    n_b = np.bincount(bucket, minlength=len(labels))
    f_b = np.bincount(bucket, weights=y, minlength=len(labels))
    total_n, total_f = len(y), int(y.sum())
    avg = total_f / total_n
    lo, hi = wilson_ci(f_b, np.maximum(n_b, 1))
    buckets = pd.DataFrame({
        "amount_range": labels, "n": n_b, "fraud": f_b.astype(int), "legit": (n_b - f_b).astype(int),
        "share_of_tx_pct": n_b / total_n * 100,
        "share_of_fraud_pct": f_b / max(total_f, 1) * 100,
        "share_of_legit_pct": (n_b - f_b) / max(total_n - total_f, 1) * 100,
    })
    with np.errstate(invalid="ignore", divide="ignore"):
        buckets["fraud_rate_pct"] = np.where(n_b > 0, f_b / np.maximum(n_b, 1) * 100, np.nan)
        buckets["ci_low_pct"] = np.where(n_b > 0, np.clip(lo, 0, None) * 100, np.nan)
        buckets["ci_high_pct"] = np.where(n_b > 0, hi * 100, np.nan)
        buckets["lift"] = buckets["fraud_rate_pct"] / (avg * 100)
    buckets["small_n"] = buckets["n"] < SMALL_N_MARK
    buckets.to_csv(OUTPUT_DIR / "amount_fraud_by_bucket.csv", index=False)

    print(f"  Средний уровень фрода: {avg:.3%}")
    print(f"  {'диапазон':<26}{'транзакций':>12}{'доля tx':>9}{'фрод':>7}{'доля фрода':>12}{'уровень':>10}{'lift':>7}")
    for _, r in buckets.iterrows():
        rate = f"{r['fraud_rate_pct']:.3f}%" if np.isfinite(r["fraud_rate_pct"]) else "—"
        lift = f"{r['lift']:.2f}" if np.isfinite(r["lift"]) else "—"
        print(f"  {r['amount_range']:<26}{int(r['n']):>12,}{r['share_of_tx_pct']:>8.1f}%{int(r['fraud']):>7,}"
              f"{r['share_of_fraud_pct']:>11.1f}%{rate:>10}{lift:>7}")

    # --- 3. Распределение положительных сумм (доли, не плотность) ---
    pos_mask = a > 0
    if pos_mask.sum() == 0:
        print("  Положительных сумм нет — график не построен.")
        return
    a_pos, y_pos = a[pos_mask], y[pos_mask]
    bins = np.logspace(np.log10(a_pos.min()), np.log10(a_pos.max()), AMOUNT_HIST_BINS + 1)
    bins[0] *= 0.999
    bins[-1] *= 1.001                                    # крайние значения попадают в интервалы
    legit_v, fraud_v = a_pos[y_pos == 0], a_pos[y_pos == 1]
    cnt_l = np.histogram(legit_v, bins=bins)[0]
    cnt_f = np.histogram(fraud_v, bins=bins)[0]
    sh_l = cnt_l / max(len(legit_v), 1) * 100
    sh_f = cnt_f / max(len(fraud_v), 1) * 100
    with np.errstate(invalid="ignore", divide="ignore"):
        rate_bin = np.where(cnt_l + cnt_f > 0, cnt_f / (cnt_l + cnt_f) * 100, np.nan)
    pd.DataFrame({"bin_left": bins[:-1], "bin_right": bins[1:], "n_legit": cnt_l, "n_fraud": cnt_f,
                  "share_of_legit_pct": sh_l, "share_of_fraud_pct": sh_f,
                  "fraud_rate_pct": rate_bin}).to_csv(OUTPUT_DIR / "amount_hist_bins.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.6), gridspec_kw={"width_ratios": [1.25, 1]})

    ax = axes[0]
    widths = np.diff(bins)
    ax.bar(bins[:-1], sh_l, width=widths, align="edge", alpha=0.6, color=PALETTE["legitimate"],
           label=f"Легитимные (n={len(legit_v):,})")
    ax.bar(bins[:-1], sh_f, width=widths, align="edge", alpha=0.6, color=PALETTE["fraud"],
           label=f"Фрод (n={len(fraud_v):,})")
    for v, color, name in ((np.median(legit_v), PALETTE["legitimate"], "медиана легитимных"),
                           (np.median(fraud_v), PALETTE["fraud"], "медиана фрода")):
        if np.isfinite(v):
            ax.axvline(v, color=color, ls="--", lw=1.4, label=f"{name}: {v:,.2f} $")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Сумма транзакции, $ (логарифмическая шкала; только суммы > 0)")
    ax.set_ylabel("Доля операций класса в интервале, %")
    ax.set_title("Распределение сумм по классам", loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)

    ax = axes[1]
    xb = np.arange(len(buckets))
    rates = buckets["fraud_rate_pct"].fillna(0).to_numpy()
    ax.bar(xb, rates, color=PALETTE["fraud"], alpha=0.85)
    ax.axhline(avg * 100, color="black", ls="--", lw=1, label=f"средний уровень фрода {avg:.3%}")
    for x, (r, s) in enumerate(zip(rates, buckets["share_of_fraud_pct"])):
        ax.text(x, r, f"{s:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xb)
    ax.set_xticklabels([lab.replace(" (возвраты и нулевые)", "") for lab in buckets["amount_range"]],
                       rotation=40, ha="right", fontsize=9)
    # symlog: один диапазон с очень высоким уровнем фрода не сжимает остальные в ноль
    ax.set_yscale("symlog", linthresh=0.05, linscale=0.5)
    ymax = max(rates.max(), avg * 100) * 2.5
    ax.set_ylim(0, ymax)
    ax.set_yticks([v for v in (0, 0.05, 0.1, 0.3, 1, 3, 10, 30, 100) if v <= ymax])
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Диапазон суммы транзакции")
    ax.set_ylabel("Уровень фрода, % (шкала symlog)")
    ax.set_title("Уровень фрода по диапазонам сумм (подпись — доля всего фрода)", loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "amount_distribution.png", bbox_inches="tight")
    plt.close()
    print("  Сохранено: amount_distribution.png, amount_quantiles.csv, amount_fraud_by_bucket.csv, "
          "amount_hist_bins.csv")


# =============================================================================
# 7. РАСПРЕДЕЛЕНИЕ ПО ЧИСЛОВЫМ ПРИЗНАКАМ
# =============================================================================

def numeric_distributions(df: pd.DataFrame) -> None:
    """Гистограммы числовых признаков с разбивкой по классам."""
    print("\n[STEP 7] Распределение числовых признаков...")

    # user_yearly_income и user_total_debt берём в числовом виде (*_num):
    # исходные столбцы — строки "$12345", гистограмма по ним строится как по
    # категориальным значениям с нечитаемой осью.
    num_cols = [
        "amount_num", "user_current_age", "user_credit_score",
        "user_yearly_income_num", "user_total_debt_num", "user_num_credit_cards"
    ]
    num_cols = [c for c in num_cols if c in df.columns]

    n_cols = 3
    n_rows = (len(num_cols) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    axes = axes.flatten()

    for i, col in enumerate(num_cols):
        for label, color in [(0, PALETTE["legitimate"]), (1, PALETTE["fraud"])]:
            subset = df[df["is_fraud"] == label][col].dropna()
            axes[i].hist(subset, bins=30, alpha=0.6, color=color, density=True,
                         label="Legitimate" if label == 0 else "Fraud")
        axes[i].set_title(col)
        axes[i].set_xlabel("Value")
        axes[i].set_ylabel("Density")
        axes[i].legend(fontsize=8)

    # Скрыть лишние оси
    for j in range(len(num_cols), len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Numeric feature distributions by class", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "numeric_distributions.png", bbox_inches="tight")
    plt.close()
    print(f"  Сохранено: numeric_distributions.png")


# =============================================================================
# 8. ФРОД ПО КАТЕГОРИАЛЬНЫМ ПРИЗНАКАМ
# =============================================================================

def categorical_fraud_rates(df: pd.DataFrame) -> None:
    """
    Доля фрода по категориальным признакам.

    Для каждой категории указаны n (в подписи оси) и 95% доверительный интервал
    Уилсона (усы). Категории НЕ отфильтровываются по n: показываются топ-15,
    отсортированные по НИЖНЕЙ границе доверительного интервала. Такая сортировка
    сама защищает от шума: категория с малым n и случайно высокой долей уйдёт
    вниз из-за широкого интервала, а категория с малым n, но убедительным
    сигналом (интервал далеко выше базовой доли) останется наверху.
    Категории с n < SMALL_N_MARK помечены звёздочкой.
    Таблица по ВСЕМ категориям сохраняется в categorical_fraud_rates.csv.
    """
    print("\n[STEP 8] Фрод по категориальным признакам...")

    cat_cols = {
        "use_chip":         "Способ оплаты",
        "mcc_description":  "Категория торговца (MCC)",
        "user_gender":      "Пол клиента",
        "card_card_brand":  "Платёжная система",
        "card_card_type":   "Тип карты",
        "card_has_chip":    "Наличие чипа",
    }
    cat_cols = {k: v for k, v in cat_cols.items() if k in df.columns}

    n_cols = 2
    n_rows = (len(cat_cols) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 5 * n_rows))
    axes = axes.flatten()

    all_stats = []

    for i, (col, title) in enumerate(cat_cols.items()):
        stats = (
            df.groupby(col)["is_fraud"]
            .agg(fraud="sum", n="count")
            .reset_index()
            .rename(columns={col: "category"})
        )
        stats["fraud_rate"] = stats["fraud"] / stats["n"]
        stats["ci_low"], stats["ci_high"] = wilson_ci(stats["fraud"], stats["n"])
        stats["small_n"] = stats["n"] < SMALL_N_MARK

        # Полная таблица (в процентах) — для текста работы
        out = stats.copy()
        out.insert(0, "feature", col)
        for c in ("fraud_rate", "ci_low", "ci_high"):
            out[f"{c}_pct"] = out.pop(c) * 100
        all_stats.append(out)

        # Топ-15 по нижней границе доверительного интервала (без фильтра по n)
        shown = stats.sort_values("ci_low", ascending=True).tail(15)

        rate = shown["fraud_rate"].to_numpy() * 100
        lo   = shown["ci_low"].to_numpy() * 100
        hi   = shown["ci_high"].to_numpy() * 100
        labels = [
            f"{c}{'*' if s else ''}  (n={n:,})"
            for c, n, s in zip(shown["category"], shown["n"], shown["small_n"])
        ]

        axes[i].barh(labels, rate, xerr=[rate - lo, hi - rate],
                     color=PALETTE["fraud"], alpha=0.8,
                     error_kw={"linewidth": 1, "capsize": 2})
        # Подписи значений ставим правее верхней границы доверительного интервала,
        # чтобы они не накладывались на усы
        for y, (r, h) in enumerate(zip(rate, hi)):
            axes[i].text(h, y, f" {r:.2f}%", va="center", fontsize=8)
        axes[i].set_xlim(0, hi.max() * 1.18)
        axes[i].set_title(title)
        axes[i].set_xlabel("Fraud rate (%), 95% CI Уилсона")
        axes[i].tick_params(axis="y", labelsize=9)

    for j in range(len(cat_cols), len(axes)):
        axes[j].set_visible(False)

    plt.suptitle(f"Fraud rate by categorical features "
                 f"(топ-15 по нижней границе 95% CI; * — категория с n < {SMALL_N_MARK})",
                 fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "categorical_fraud_rates.png", bbox_inches="tight")
    plt.close()

    pd.concat(all_stats, ignore_index=True).to_csv(
        OUTPUT_DIR / "categorical_fraud_rates.csv", index=False
    )
    print(f"  Сохранено: categorical_fraud_rates.png, categorical_fraud_rates.csv")


# =============================================================================
# 9. КОРРЕЛЯЦИОННАЯ МАТРИЦА
# =============================================================================

def _fisher_ci(r: float, n: int, z: float = 1.96):
    """95% доверительный интервал коэффициента корреляции (преобразование Фишера)."""
    r = float(np.clip(r, -0.999999, 0.999999))
    half = z / np.sqrt(max(n - 3, 1))
    return float(np.tanh(np.arctanh(r) - half)), float(np.tanh(np.arctanh(r) + half))


def correlation_matrix(df: pd.DataFrame) -> None:
    """
    Корреляции числовых признаков.

    1. correlation_matrix.png / .csv: матрица корреляций Пирсона между числовыми
       признаками и целевой переменной. Для пары «бинарная метка (0/1) - количественный
       признак» коэффициент Пирсона совпадает с точечно-бисериальным коэффициентом
       (r_pb), поэтому строка is_fraud матрицы - это и есть r_pb.
    2. target_association.csv / .png: для каждого числового признака
         - r_pb с p-значением и 95% интервалом (Фишер);
         - ранговый бисериальный коэффициент r_rb = 2*AUC - 1 (U-критерий Манна-Уитни):
           не зависит от формы распределения и монотонных преобразований, поэтому
           устойчив к тяжёлым хвостам (доходы, долг) и редкому классу.
       При доле фрода около 0,15% максимально достижимое |r_pb| невелико, поэтому
       r_pb нужно читать вместе с r_rb и сравнением по группам.
    3. vif.csv: коэффициенты инфляции дисперсии (VIF = диагональ обратной корреляционной
       матрицы признаков) - количественная оценка мультиколлинеарности.
    4. high_correlation_pairs.csv: пары признаков с |r| >= 0,5.
    """
    print("\n[STEP 9] Корреляционная матрица...")
    from scipy import stats

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # Исключаем идентификаторы
    exclude = ["id", "client_id", "card_id", "merchant_id",
               "user_birth_year", "user_birth_month",
               # Идентификаторы и коды: числовое значение не имеет количественного
               # смысла, корреляции с ними (например, zip ↔ longitude = -0.86)
               # отражают географию или случайную нумерацию, а не связь признаков.
               "card_client_id", "card_card_number", "card_cvv", "zip"]
    num_cols = [c for c in num_cols if c not in exclude]
    feat_cols = [c for c in num_cols if c != "is_fraud"]

    corr = df[num_cols].corr()
    corr.round(4).to_csv(OUTPUT_DIR / "correlation_matrix.csv")

    fig, ax = plt.subplots(figsize=(max(10, len(num_cols)), max(8, len(num_cols) * 0.8)))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
        center=0, linewidths=0.5, ax=ax,
        annot_kws={"size": 8}
    )
    ax.set_title("Correlation matrix (numeric features)", fontsize=13)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_matrix.png", bbox_inches="tight")
    plt.close()
    print("  Сохранено: correlation_matrix.png, correlation_matrix.csv")

    # --- 2. Связь признаков с целевой переменной: r_pb и ранговый бисериальный ---
    y = df["is_fraud"].to_numpy().astype(int)
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    rows = []
    for c in feat_cols:
        x = df[c].to_numpy(dtype=float)
        ok = np.isfinite(x)
        xo, yo = x[ok], y[ok]
        r_pb, p_pb = stats.pointbiserialr(yo, xo)
        lo, hi = _fisher_ci(r_pb, len(xo))
        u = stats.mannwhitneyu(xo[yo == 1], xo[yo == 0], alternative="two-sided", method="asymptotic")
        auc = u.statistic / (int((yo == 1).sum()) * int((yo == 0).sum()))
        rows.append({
            "feature": c, "n": int(ok.sum()),
            "mean_legit": float(xo[yo == 0].mean()), "mean_fraud": float(xo[yo == 1].mean()),
            "median_legit": float(np.median(xo[yo == 0])), "median_fraud": float(np.median(xo[yo == 1])),
            "r_pb": float(r_pb), "r_pb_p_value": float(p_pb), "r_pb_ci_low": lo, "r_pb_ci_high": hi,
            "rank_biserial": float(2 * auc - 1), "rank_biserial_p_value": float(u.pvalue),
        })
    assoc = pd.DataFrame(rows).sort_values("rank_biserial", key=lambda s: s.abs(), ascending=False)
    assoc.to_csv(OUTPUT_DIR / "target_association.csv", index=False)
    print(f"  Классов в расчёте: легитимных {n0:,}, фрода {n1:,}; доля фрода {n1 / (n0 + n1):.4%}")
    print(assoc[["feature", "r_pb", "r_pb_p_value", "rank_biserial"]].round(4).to_string(index=False))

    # --- 3. VIF ---
    cf = df[feat_cols].corr().to_numpy()
    try:
        vif = np.diag(np.linalg.inv(cf))
    except np.linalg.LinAlgError:
        vif = np.diag(np.linalg.pinv(cf))
    vif_df = (pd.DataFrame({"feature": feat_cols, "vif": vif})
              .sort_values("vif", ascending=False).reset_index(drop=True))
    vif_df["vif_gt_5"] = vif_df["vif"] > 5
    vif_df["vif_gt_10"] = vif_df["vif"] > 10
    vif_df.to_csv(OUTPUT_DIR / "vif.csv", index=False)
    print("  VIF (больше 5 - заметная, больше 10 - сильная мультиколлинеарность):")
    print(vif_df.head(8).round(2).to_string(index=False))

    # --- 4. Пары с высокой корреляцией ---
    cc = df[feat_cols].corr()
    pairs = []
    for i, a in enumerate(feat_cols):
        for b in feat_cols[i + 1:]:
            if abs(cc.loc[a, b]) >= 0.5:
                pairs.append({"feature_a": a, "feature_b": b, "pearson": float(cc.loc[a, b])})
    pd.DataFrame(pairs, columns=["feature_a", "feature_b", "pearson"]).sort_values(
        "pearson", key=lambda s: s.abs(), ascending=False).to_csv(
        OUTPUT_DIR / "high_correlation_pairs.csv", index=False)

    # --- Рисунок: r_pb с интервалом, ранговый бисериальный, VIF ---
    a = assoc.iloc[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(16, max(5, 0.45 * len(a) + 1.5)), sharey=False)
    ypos = np.arange(len(a))
    axes[0].barh(ypos, a["r_pb"], color="#4C72B0")
    axes[0].errorbar(a["r_pb"], ypos, xerr=[a["r_pb"] - a["r_pb_ci_low"], a["r_pb_ci_high"] - a["r_pb"]],
                     fmt="none", ecolor="black", capsize=2, lw=0.8)
    axes[0].set_yticks(ypos, a["feature"]); axes[0].axvline(0, color="black", lw=0.8)
    axes[0].set_title("Точечно-бисериальный r_pb\n(= Пирсон с меткой 0/1), 95% ДИ")
    for ax_ in axes[:2]:
        ax_.xaxis.set_major_locator(mticker.MaxNLocator(5))
    axes[1].barh(ypos, a["rank_biserial"], color="#DD8452")
    axes[1].set_yticks(ypos, [""] * len(a)); axes[1].axvline(0, color="black", lw=0.8)
    axes[1].set_title("Ранговый бисериальный r_rb = 2·AUC − 1\n(Манн-Уитни)")
    v = vif_df.iloc[::-1]
    axes[2].barh(np.arange(len(v)), v["vif"], color="#55A868")
    axes[2].set_yticks(np.arange(len(v)), v["feature"])
    for thr in (5, 10):
        axes[2].axvline(thr, color="red", ls="--", lw=0.8)
    axes[2].set_title("VIF (пороги 5 и 10)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "target_association.png", bbox_inches="tight")
    plt.close()
    print("  Сохранено: target_association.csv / .png, vif.csv, high_correlation_pairs.csv")


# =============================================================================
# 10. ФРОД ПО ЧАСАМ И ДНЯМ НЕДЕЛИ
# =============================================================================

DAY_NAMES = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]
# Год участвует в проверке устойчивости часового профиля, если в нём не меньше
# стольких случаев фрода (иначе профиль из 24 точек - шум).
TIME_STABILITY_MIN_FRAUD = 100


def _time_rate_table(key: pd.Series, y: pd.Series, active: pd.Series, labels: dict) -> pd.DataFrame:
    """Таблица по часам / дням недели: n, фрод, уровень, CI, lift, доли; отдельно - без месяцев без фрода."""
    total_n, total_f = len(y), int(y.sum())
    avg = total_f / total_n
    t = pd.DataFrame({"k": key, "y": y}).groupby("k")["y"].agg(n="size", fraud="sum")
    lo, hi = wilson_ci(t["fraud"], t["n"])
    t["fraud_rate_pct"] = t["fraud"] / t["n"] * 100
    t["ci_low_pct"], t["ci_high_pct"] = np.clip(lo, 0, None) * 100, hi * 100
    t["lift"] = t["fraud_rate_pct"] / (avg * 100)
    t["share_of_tx_pct"] = t["n"] / total_n * 100
    t["share_of_fraud_pct"] = t["fraud"] / max(total_f, 1) * 100
    # Без месяцев, где размеченного фрода нет вовсе: они снижают уровень фрода
    # всех часов, и важно убедиться, что форма профиля от них не зависит.
    ta = pd.DataFrame({"k": key[active], "y": y[active]}).groupby("k")["y"].agg(n="size", fraud="sum")
    avg_a = ta["fraud"].sum() / max(ta["n"].sum(), 1)
    t["fraud_rate_active_months_pct"] = (ta["fraud"] / ta["n"] * 100).reindex(t.index)
    t["lift_active_months"] = t["fraud_rate_active_months_pct"] / (avg_a * 100)
    t.insert(0, "label", [labels.get(k, str(k)) for k in t.index])
    return t


def time_patterns(df: pd.DataFrame) -> None:
    """
    Паттерны фрода по часу суток и дню недели.

    Таблицы:
      time_patterns_by_hour.csv, time_patterns_by_dow.csv - n, фрод, уровень фрода,
          95% CI Уилсона, lift, доли; уровень фрода без месяцев с нулевым фродом;
      time_patterns_by_year.csv - уровень фрода по году и часу (длинный формат);
      time_patterns_stability.csv - для каждого года с достаточным числом фрода:
          ранговая корреляция (Спирмен) часового и дневного профиля года с профилем
          ОСТАЛЬНЫХ лет и три пиковых часа года. Высокая корреляция - профиль устойчив.
    График (time_patterns.png) не изменился.
    """
    print("\n[STEP 10] Временные паттерны фрода...")
    from scipy import stats

    hour = df["date"].dt.hour
    dow = df["date"].dt.dayofweek
    year = df["date"].dt.year
    y = df["is_fraud"].astype(int)
    month = df["date"].dt.to_period("M")
    fraud_by_month = y.groupby(month).sum()
    active = month.isin(fraud_by_month[fraud_by_month > 0].index)

    by_hour = _time_rate_table(hour, y, active, {h: f"{h:02d}:00–{h:02d}:59" for h in range(24)})
    by_dow = _time_rate_table(dow, y, active, dict(enumerate(DAY_NAMES)))
    by_hour.rename_axis("hour").to_csv(OUTPUT_DIR / "time_patterns_by_hour.csv")
    by_dow.rename_axis("dayofweek").to_csv(OUTPUT_DIR / "time_patterns_by_dow.csv")

    avg = y.mean()
    print(f"  Средний уровень фрода: {avg:.3%}; месяцев без фрода исключено во второй колонке: "
          f"{int((fraud_by_month == 0).sum())}")
    print("  По часам: уровень фрода, % (без месяцев без фрода, %), lift")
    for h, r in by_hour.iterrows():
        print(f"    {h:02d} ч: {r['fraud_rate_pct']:.3f} ({r['fraud_rate_active_months_pct']:.3f})  "
              f"lift {r['lift']:.2f}  доля фрода {r['share_of_fraud_pct']:.1f}%")
    print("  По дням недели:")
    for d, r in by_dow.iterrows():
        print(f"    {r['label']}: {r['fraud_rate_pct']:.3f} ({r['fraud_rate_active_months_pct']:.3f})  "
              f"lift {r['lift']:.2f}  доля фрода {r['share_of_fraud_pct']:.1f}%")
    rho_h = stats.spearmanr(by_hour["fraud_rate_pct"], by_hour["fraud_rate_active_months_pct"]).statistic
    rho_d = stats.spearmanr(by_dow["fraud_rate_pct"], by_dow["fraud_rate_active_months_pct"]).statistic
    print(f"  Совпадение формы профиля со всеми месяцами и без месяцев без фрода (Спирмен): "
          f"часы {rho_h:.2f}, дни недели {rho_d:.2f}")

    # --- Устойчивость по годам ---
    yh = pd.DataFrame({"year": year, "hour": hour, "y": y}).groupby(["year", "hour"])["y"].agg(n="size", fraud="sum")
    yh["fraud_rate_pct"] = yh["fraud"] / yh["n"] * 100
    yh.reset_index().to_csv(OUTPUT_DIR / "time_patterns_by_year.csv", index=False)
    yd = pd.DataFrame({"year": year, "dow": dow, "y": y}).groupby(["year", "dow"])["y"].agg(n="size", fraud="sum")

    stab = []
    for yr, fr in y.groupby(year).sum().items():
        if fr < TIME_STABILITY_MIN_FRAUD:
            stab.append({"year": int(yr), "fraud": int(fr), "used": False})
            continue
        rows = {}
        for name, tab, idx in (("hour", yh, range(24)), ("dow", yd, range(7))):
            own = tab.xs(yr, level="year").reindex(idx)
            rest = tab.drop(index=yr, level="year").groupby(level=1)[["n", "fraud"]].sum().reindex(idx)
            r_own = own["fraud"] / own["n"]
            r_rest = rest["fraud"] / rest["n"]
            rows[name] = (stats.spearmanr(r_own, r_rest, nan_policy="omit").statistic, r_own)
        peaks = rows["hour"][1].sort_values(ascending=False).index[:3]
        stab.append({"year": int(yr), "fraud": int(fr), "used": True,
                     "spearman_hour_vs_other_years": float(rows["hour"][0]),
                     "spearman_dow_vs_other_years": float(rows["dow"][0]),
                     "peak_hours": ", ".join(f"{int(h):02d}" for h in sorted(peaks)),
                     "peak_day": DAY_NAMES[int(rows["dow"][1].idxmax())]})
    stab = pd.DataFrame(stab)
    stab.to_csv(OUTPUT_DIR / "time_patterns_stability.csv", index=False)
    used = stab[stab["used"]]
    if len(used):
        print(f"  Устойчивость по годам (годы с ≥ {TIME_STABILITY_MIN_FRAUD} фрода): корреляция профиля года "
              f"с остальными годами — часы {used['spearman_hour_vs_other_years'].min():.2f}…"
              f"{used['spearman_hour_vs_other_years'].max():.2f}, дни недели "
              f"{used['spearman_dow_vs_other_years'].min():.2f}…{used['spearman_dow_vs_other_years'].max():.2f}")
        for _, r in used.iterrows():
            print(f"    {int(r['year'])}: фрода {int(r['fraud']):,}; пиковые часы {r['peak_hours']}; "
                  f"пиковый день {r['peak_day']}; r_s часы {r['spearman_hour_vs_other_years']:.2f}, "
                  f"дни {r['spearman_dow_vs_other_years']:.2f}")

    # --- График (без изменений) ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar(by_hour.index, by_hour["fraud_rate_pct"].values, color=PALETTE["fraud"], alpha=0.8)
    axes[0].set_title("Fraud rate by hour of day")
    axes[0].set_xlabel("Hour")
    axes[0].set_ylabel("Fraud rate (%)")
    axes[0].set_xticks(range(0, 24))
    axes[1].bar([DAY_NAMES[i] for i in by_dow.index], by_dow["fraud_rate_pct"].values,
                color=PALETTE["fraud"], alpha=0.8)
    axes[1].set_title("Fraud rate by day of week")
    axes[1].set_xlabel("Day")
    axes[1].set_ylabel("Fraud rate (%)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "time_patterns.png")
    plt.close()
    print("  Сохранено: time_patterns.png, time_patterns_by_hour.csv, time_patterns_by_dow.csv, "
          "time_patterns_by_year.csv, time_patterns_stability.csv")


# =============================================================================
# 11. ДИНАМИКА СПОСОБА ОПЛАТЫ ВО ВРЕМЕНИ
# =============================================================================

def payment_method_over_time(df: pd.DataFrame) -> None:
    """
    Динамика структуры способов оплаты (use_chip) по месяцам и её
    сопоставление с динамикой fraud rate (STEP 5).

    Мотивация: по данным categorical_fraud_rates доля фрода для
    Online Transaction на порядок выше, чем для Chip/Swipe. Если доля
    онлайн-транзакций менялась во времени — например, из-за перехода
    на чиповые карты после EMV liability shift в США (октябрь 2015,
    отмечен на графике вертикальной линией как справочная точка,
    не как часть препроцессинга) — это может объяснять часть
    нестационарности fraud rate, видимой на fraud_over_time.png.

    Корреляция считается описательно (Pearson, по месячным рядам) и
    НЕ подразумевает причинно-следственной связи — совпадающая динамика
    может объясняться и другими общими факторами.
    """
    print("\n[STEP 11] Динамика способа оплаты во времени...")

    if "use_chip" not in df.columns:
        print("  Пропущено: нет столбца use_chip.")
        return

    df_t = df.copy()
    df_t["month"] = df_t["date"].dt.to_period("M")

    # --- Доля каждого способа оплаты по месяцам (среди ВСЕХ транзакций месяца) ---
    monthly_counts = (
        df_t.groupby(["month", "use_chip"])
        .size()
        .unstack(fill_value=0)
    )
    monthly_share = monthly_counts.div(monthly_counts.sum(axis=1), axis=0) * 100
    monthly_share.index = monthly_share.index.to_timestamp()

    # --- Fraud rate по месяцам (та же агрегация, что и в fraud_over_time) ---
    monthly_fraud = df_t.groupby("month")["is_fraud"].mean() * 100
    monthly_fraud.index = monthly_fraud.index.to_timestamp()

    # --- Корреляция доли Online-транзакций и fraud rate по месяцам ---
    online_col = "Online Transaction"
    corr = None
    if online_col in monthly_share.columns:
        joined = pd.concat(
            [monthly_share[online_col], monthly_fraud], axis=1
        ).dropna()
        joined.columns = ["online_share", "fraud_rate"]
        if len(joined) > 2:
            corr = joined["online_share"].corr(joined["fraud_rate"])

    # --- График: доля способов оплаты + fraud rate на общей временной оси ---
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)

    for col in monthly_share.columns:
        axes[0].plot(
            monthly_share.index, monthly_share[col],
            label=col, linewidth=1.8,
            color=PAYMENT_PALETTE.get(col),
        )
    axes[0].set_title("Доля способов оплаты по месяцам")
    axes[0].set_ylabel("Доля транзакций (%)")
    axes[0].legend(loc="upper left", fontsize=9)
    axes[0].axvline(EMV_SHIFT_DATE, color="gray", linestyle="--", linewidth=1)
    axes[0].text(
        EMV_SHIFT_DATE, axes[0].get_ylim()[1] * 0.95,
        " EMV liability shift (окт. 2015)",
        fontsize=8, color="gray", va="top",
    )

    axes[1].plot(monthly_fraud.index, monthly_fraud.values,
                 color=PALETTE["fraud"], linewidth=1.5)
    axes[1].fill_between(monthly_fraud.index, monthly_fraud.values,
                          alpha=0.3, color=PALETTE["fraud"])
    axes[1].set_title("Monthly fraud rate (для сравнения)")
    axes[1].set_ylabel("Fraud rate (%)")
    axes[1].set_xlabel("Date")
    axes[1].axvline(EMV_SHIFT_DATE, color="gray", linestyle="--", linewidth=1)

    title = "Способ оплаты во времени vs. fraud rate"
    if corr is not None:
        title += f"  (r Online share ↔ fraud rate = {corr:.2f})"
    plt.suptitle(title, fontsize=12, y=1.01)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "payment_method_over_time.png", bbox_inches="tight")
    plt.close()

    monthly_share.to_csv(OUTPUT_DIR / "payment_method_over_time.csv")

    print(f"  Сохранено: payment_method_over_time.png, payment_method_over_time.csv")
    if corr is not None:
        print(f"  Корреляция доли Online-транзакций и fraud rate по месяцам: r = {corr:.3f}")
    else:
        print("  Корреляция не посчитана (недостаточно пересекающихся месяцев "
              "или нет столбца 'Online Transaction').")


# =============================================================================
# 12. ДИНАМИКА MCC-КАТЕГОРИЙ ВЫСОКОГО РИСКА ВО ВРЕМЕНИ
# =============================================================================

def mcc_risk_over_time(df: pd.DataFrame, top_n: int = 6, min_n: int = MIN_N_FOR_MONTHLY_SHARE) -> None:
    """
    Доля транзакций по MCC-категориям с наивысшим fraud rate (из
    categorical_fraud_rates) — динамика во времени.

    Проверяет вторую гипотезу в том же духе, что и payment_method_over_time:
    не связана ли нестационарность fraud rate также со сдвигом структуры
    торговых категорий (например, ростом доли Cruise Lines / Music Stores
    в отдельные периоды), а не только со способом оплаты.

    Доля каждой категории считается от ОБЩЕГО числа транзакций за месяц
    (не только среди top_n категорий), чтобы цифры были сопоставимы
    с payment_method_over_time.png.
    """
    print("\n[STEP 12] Динамика MCC-категорий высокого риска во времени...")

    if "mcc_description" not in df.columns:
        print("  Пропущено: нет столбца mcc_description.")
        return

    # --- Отбор top_n категорий по fraud rate среди категорий с n >= min_n ---
    mcc_stats = (
        df.groupby("mcc_description")["is_fraud"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "fraud_rate", "count": "n"})
    )
    mcc_stats = mcc_stats[mcc_stats["n"] >= min_n]
    if mcc_stats.empty:
        print(f"  Пропущено: нет MCC-категорий с n >= {min_n}.")
        return

    top_categories = (
        mcc_stats.sort_values("fraud_rate", ascending=False)
        .head(top_n)
        .index.tolist()
    )

    # --- Доля каждой top-категории от ВСЕХ транзакций за месяц ---
    df_t = df.copy()
    df_t["month"] = df_t["date"].dt.to_period("M")

    total_per_month = df_t.groupby("month").size()
    top_counts = (
        df_t[df_t["mcc_description"].isin(top_categories)]
        .groupby(["month", "mcc_description"])
        .size()
        .unstack(fill_value=0)
        .reindex(total_per_month.index, fill_value=0)
    )
    # На случай, если какая-то топ-категория отсутствует после reindex
    top_counts = top_counts.reindex(columns=top_categories, fill_value=0)
    monthly_share = top_counts.div(total_per_month, axis=0) * 100
    monthly_share.index = monthly_share.index.to_timestamp()

    # --- График ---
    fig, ax = plt.subplots(figsize=(14, 6))
    for col in top_categories:
        ax.plot(monthly_share.index, monthly_share[col], label=col, linewidth=1.6)
    ax.set_title(f"Доля транзакций по топ-{top_n} MCC-категориям высокого риска "
                 f"(от общего трафика, %)")
    ax.set_ylabel("Доля транзакций (%)")
    ax.set_xlabel("Date")
    ax.legend(fontsize=8, loc="upper left")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "mcc_risk_over_time.png", bbox_inches="tight")
    plt.close()

    monthly_share.to_csv(OUTPUT_DIR / "mcc_risk_over_time.csv")
    mcc_stats.loc[top_categories].to_csv(OUTPUT_DIR / "mcc_risk_top_categories.csv")

    print(f"  Топ-{top_n} категорий по fraud rate (n >= {min_n}): {top_categories}")
    print(f"  Сохранено: mcc_risk_over_time.png, mcc_risk_over_time.csv, "
          f"mcc_risk_top_categories.csv")


# =============================================================================
# ОБЩИЕ ПОМОЩНИКИ ДЛЯ ШАГОВ 13–16
# =============================================================================

ZERO_MONTH_COLOR = "#9A9A9A"   # заливка месяцев без выявленного фрода

# Граница train/test из экспериментальной части (временной сплит)
TEST_START_DATE = pd.Timestamp("2018-01-01")

# Порог «категория заметно рискованнее среднего»: фрода в категории
# больше, чем ожидалось бы при средней доле по всем транзакциям, в LIFT_THRESHOLD раз
LIFT_THRESHOLD = 2.0

# Стековый график по MCC: первые 7 слотов проверенной категориальной палитры
# (порядок важен — соседние цвета различимы и при дальтонизме); остальное — серый.
MCC_STACK_TOP_N = 7
MCC_STACK_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
MCC_OTHER_COLOR = "#b8b8b4"
MCC_OTHER_LABEL = "Остальные категории"

# Доли по месяцам считаются только для месяцев, где фрода не меньше этого числа
# (при 1–3 случаях долевая структура — шум)
MIN_FRAUD_FOR_SHARE = 10


def _mark_split(axes, dates) -> None:
    """
    В области full отмечает границу train/test вертикальной линией на графиках
    с календарной осью X. Если данные не пересекают границу (область train или
    test), ничего не рисует.
    """
    dates = pd.DatetimeIndex(dates)
    if not (dates.min() < TEST_START_DATE <= dates.max()):
        return
    axes = np.atleast_1d(axes)
    for ax in axes:
        ax.axvline(TEST_START_DATE, color="black", linestyle="--", linewidth=1)
    axes[0].text(TEST_START_DATE, 0.97, " test →", transform=axes[0].get_xaxis_transform(),
                 va="top", ha="left", fontsize=9)


def _period_split_year(y_min: int, y_max: int) -> int:
    """
    Год, с которого начинается период B в проверках устойчивости мерчантов: годы
    выборки делятся пополам (train 2010-2017 -> A: 2010-2013, B: 2014-2017;
    full 2010-2019 -> A: 2010-2014, B: 2015-2019; test 2018-2019 -> A: 2018, B: 2019).
    Граница зависит только от диапазона лет области, поэтому внутри train
    периоды A и B не затрагивают тест.
    """
    return int(y_min) + (int(y_max) - int(y_min) + 1) // 2


def _contiguous_blocks(periods) -> list:
    """Непрерывные блоки подряд идущих месяцев: список (начало, конец) в Period."""
    blocks = []
    if len(periods) == 0:
        return blocks
    start = prev = periods[0]
    for p in periods[1:]:
        if (p - prev).n != 1:
            blocks.append((start, prev))
            start = p
        prev = p
    blocks.append((start, prev))
    return blocks


def _shade_blocks(axes, blocks) -> None:
    """Серая заливка блоков месяцев на всех осях."""
    for s, e in blocks:
        x0 = s.to_timestamp() - pd.Timedelta(days=15)
        x1 = e.to_timestamp() + pd.Timedelta(days=15)
        for ax in axes:
            ax.axvspan(x0, x1, color=ZERO_MONTH_COLOR, alpha=0.25, linewidth=0, zorder=0)


def _annotate_no_overlap(ax, points, fontsize: float = 8.5) -> None:
    """
    Подписи точек без пересечений друг с другом и без выхода за пределы осей.
    points — список (x, y, текст) в порядке важности. Подпись, для которой
    не нашлось свободного места, пропускается.
    """
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axbox = ax.get_window_extent(renderer)
    placed = []
    candidates = [(8, 6, "left"), (8, -12, "left"), (-8, 6, "right"), (-8, -12, "right"),
                  (8, 20, "left"), (-8, 20, "right"), (8, -26, "left"), (-8, -26, "right")]
    for x, y, text in points:
        for dx, dy, ha in candidates:
            ann = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points",
                              fontsize=fontsize, ha=ha, color="#222222")
            bb = ann.get_window_extent(renderer).expanded(1.02, 1.1)
            inside = (axbox.x0 <= bb.x0 and bb.x1 <= axbox.x1
                      and axbox.y0 <= bb.y0 and bb.y1 <= axbox.y1)
            if inside and not any(bb.overlaps(p) for p in placed):
                placed.append(bb)
                break
            ann.remove()


def _short(text: str, width: int = 34) -> str:
    """Сокращает длинное название категории для подписи на графике."""
    text = str(text).replace(" - Musical Instruments", "")
    return text if len(text) <= width else text[: width - 1] + "…"


# =============================================================================
# 13. ОБЪЁМ ТРАНЗАКЦИЙ И ФРОД ПО МЕСЯЦАМ (ПРОВЕРКА «НУЛЕВЫХ» МЕСЯЦЕВ)
# =============================================================================


def volume_vs_fraud_over_time(df: pd.DataFrame) -> None:
    """
    Сопоставляет общее число транзакций и число выявленного фрода по месяцам.

    Цель: показать, что в месяцы с нулевым числом фрода поток транзакций
    НЕ пропадает (то есть ноль — не следствие отсутствия данных за месяц).

    Две панели с общей осью X вместо двойной оси Y: масштабы несопоставимы
    (десятки тысяч транзакций против сотен случаев фрода). Месяцы с fraud = 0
    залиты серым на обеих панелях.

    Важно: график показывает, что ТРАНЗАКЦИИ в таких месяцах есть, но не
    объясняет, почему там нет фрода (реальное отсутствие или неразмеченный фрод).
    """
    print("\n[STEP 13] Объём транзакций и фрод по месяцам...")

    month = df["date"].dt.to_period("M")
    monthly = df.groupby(month).agg(total=("is_fraud", "count"),
                                    fraud=("is_fraud", "sum"))
    monthly.index = monthly.index.to_timestamp()
    monthly["zero_fraud"] = monthly["fraud"] == 0

    # Календарная полнота: есть ли месяцы без единой транзакции в данных
    full_range = pd.date_range(monthly.index.min(), monthly.index.max(), freq="MS")
    absent = full_range.difference(monthly.index)
    print(f"  Месяцев в диапазоне: {len(full_range)}; "
          f"месяцев без единой транзакции: {len(absent)}")

    # Непрерывные блоки нулевых месяцев
    zero_idx = monthly.index[monthly["zero_fraud"]]
    blocks = _contiguous_blocks(zero_idx.to_period("M"))

    rows = []
    for s, e in blocks:
        part = monthly.loc[s.to_timestamp():e.to_timestamp()]
        rows.append({
            "start": str(s), "end": str(e), "n_months": len(part),
            "total_transactions": int(part["total"].sum()),
            "mean_monthly_transactions": round(part["total"].mean()),
            "fraud": int(part["fraud"].sum()),
        })
    blocks_df = pd.DataFrame(rows)

    zero_m = monthly[monthly["zero_fraud"]]
    act_m = monthly[~monthly["zero_fraud"]]
    n_zero, n_all = len(zero_m), len(monthly)
    if n_zero:
        print(f"  Месяцев с fraud = 0: {n_zero} из {n_all}, блоков: {len(blocks)}")
        print(f"  Транзакций в нулевых месяцах: медиана {zero_m['total'].median():,.0f} "
              f"(мин {zero_m['total'].min():,}, макс {zero_m['total'].max():,}); "
              f"всего {zero_m['total'].sum():,} ({zero_m['total'].sum() / monthly['total'].sum():.1%} всех транзакций)")
        print(f"  Транзакций в остальных месяцах: медиана {act_m['total'].median():,.0f} "
              f"(мин {act_m['total'].min():,}, макс {act_m['total'].max():,})")
        print(blocks_df.to_string(index=False))
    else:
        print("  Месяцев с fraud = 0 нет.")

    # ---- график ----
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1]})

    axes[0].bar(monthly.index, monthly["total"], width=20, color=PALETTE["legitimate"])
    axes[0].set_title("Общее число транзакций по месяцам", loc="left")
    axes[0].set_ylabel("Транзакций в месяц")
    axes[0].set_ylim(0, monthly["total"].max() * 1.25)
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))

    axes[1].bar(monthly.index, monthly["fraud"], width=20, color=PALETTE["fraud"])
    axes[1].set_title("Выявленный фрод по месяцам (is_fraud = 1)", loc="left")
    axes[1].set_ylabel("Случаев фрода в месяц")
    axes[1].set_ylim(0, max(monthly["fraud"].max() * 1.1, 1))
    axes[1].xaxis.set_major_locator(mdates.YearLocator())
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[1].set_xlabel("Месяц")

    _shade_blocks(axes, blocks)
    _mark_split(axes, monthly.index)

    if n_zero:
        label = (f"Месяцы без выявленного фрода: {n_zero} из {n_all} "
                 f"(в них в среднем {zero_m['total'].mean():,.0f} транзакций/мес, "
                 f"в остальных {act_m['total'].mean():,.0f})")
        axes[0].legend(handles=[Patch(facecolor=ZERO_MONTH_COLOR, alpha=0.25, label=label)],
                       loc="upper left", frameon=False, fontsize=10)

    fig.suptitle("Объём транзакций и выявленный фрод по месяцам", fontsize=13)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "volume_vs_fraud_over_time.png")
    plt.close()

    monthly.to_csv(OUTPUT_DIR / "volume_vs_fraud_over_time.csv")
    blocks_df.to_csv(OUTPUT_DIR / "zero_fraud_blocks.csv", index=False)
    print("  Сохранено: volume_vs_fraud_over_time.png, volume_vs_fraud_over_time.csv, "
          "zero_fraud_blocks.csv")


# =============================================================================
# 14. ОБЪЁМ ТРАНЗАКЦИЙ И ФРОД ПО MCC-КАТЕГОРИЯМ
# =============================================================================

def mcc_volume_vs_fraud(df: pd.DataFrame) -> None:
    """
    Для каждой MCC-категории: число транзакций (ось X) и число случаев фрода
    (ось Y), обе оси логарифмические. Пунктир — ожидаемое число случаев фрода
    при средней доле по всем транзакциям; точки выше пунктира — категории,
    где фрода больше ожидаемого. Категории без фрода показаны на отметке «0».

    Показывает то, чего не видно на графике доли фрода (STEP 8): сколько фрода
    приходится на крупные категории и сколько — на редкие.
    Категории с n < SMALL_N_MARK помечены пустыми маркерами.
    """
    print("\n[STEP 14] Объём транзакций и фрод по MCC-категориям...")

    codes = (df[["mcc_description", "mcc"]].drop_duplicates()
             .assign(mcc=lambda d: d["mcc"].astype(str))
             .groupby("mcc_description")["mcc"].agg(lambda s: "/".join(sorted(s))))
    g = df.groupby("mcc_description").agg(n=("is_fraud", "size"), fraud=("is_fraud", "sum"))
    g["mcc_codes"] = codes

    total_n, total_fraud = g["n"].sum(), g["fraud"].sum()
    avg = total_fraud / total_n
    g["fraud_rate_pct"] = g["fraud"] / g["n"] * 100
    g["expected_fraud"] = g["n"] * avg
    g["lift"] = g["fraud"] / g["expected_fraud"]
    g["share_of_fraud_pct"] = g["fraud"] / total_fraud * 100
    g["share_of_n_pct"] = g["n"] / total_n * 100
    g["small_n"] = g["n"] < SMALL_N_MARK
    lo, hi = wilson_ci(g["fraud"], g["n"])
    g["ci_low_pct"], g["ci_high_pct"] = lo * 100, hi * 100
    g = g.sort_values("fraud", ascending=False)

    top5 = g.head(5)
    risky = g[g["lift"] >= LIFT_THRESHOLD]
    zero = g[g["fraud"] == 0]
    print(f"  Категорий: {len(g)}; средняя доля фрода {avg:.3%}")
    print(f"  Топ-5 по числу фрода: {top5['share_of_fraud_pct'].sum():.1f}% фрода "
          f"на {top5['share_of_n_pct'].sum():.1f}% транзакций")
    print(f"  Категорий с лифтом >= {LIFT_THRESHOLD:g}: {len(risky)}; в них "
          f"{risky['share_of_fraud_pct'].sum():.1f}% фрода на {risky['share_of_n_pct'].sum():.1f}% транзакций")
    print(f"  Категорий без фрода: {len(zero)} ({zero['n'].sum():,} транзакций)")

    # ---- график ----
    fig, ax = plt.subplots(figsize=(11, 7.2))
    y = g["fraud"].clip(lower=0.5)
    xmin, xmax = g["n"].min() * 0.6, g["n"].max() * 2.5
    ymax = g["fraud"].max() * 3
    xs = np.logspace(np.log10(xmin), np.log10(xmax), 50)
    ax.plot(xs, xs * avg, color="#9A9A9A", lw=1, ls="--", zorder=1)
    ax.plot(xs, xs * avg * 10, color="#9A9A9A", lw=1.4, ls=":", zorder=1)

    big, small = g[~g["small_n"]], g[g["small_n"]]
    ax.scatter(big["n"], y[big.index], s=34, color=PALETTE["legitimate"],
               edgecolors="white", linewidths=0.8, zorder=3)
    ax.scatter(small["n"], y[small.index], s=40, facecolors="white",
               edgecolors=PALETTE["legitimate"], linewidths=1.6, zorder=3)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(0.35, ymax)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " ")))
    decades = [10 ** k for k in range(0, int(np.ceil(np.log10(ymax))) + 1) if 10 ** k <= ymax]
    ax.set_yticks([0.5] + decades)
    ax.set_yticklabels(["0"] + [f"{d:,.0f}".replace(",", " ") for d in decades])
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.grid(True, which="major", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("Транзакций в категории (логарифмическая шкала)")
    ax.set_ylabel("Случаев фрода в категории (логарифмическая шкала)")
    ax.set_title(f"Объём транзакций и фрод по MCC-категориям ({len(g)} категорий)", loc="left")

    from matplotlib.lines import Line2D
    ax.legend(handles=[
        Line2D([], [], color="#9A9A9A", ls="--", lw=1, label=f"ожидаемый фрод при средней доле {avg:.2%}"),
        Line2D([], [], color="#9A9A9A", ls=":", lw=1.4, label="при доле в 10 раз выше средней"),
        Line2D([], [], marker="o", ls="", color=PALETTE["legitimate"], markeredgecolor="white",
               label=f"категория, n ≥ {SMALL_N_MARK}"),
        Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=PALETTE["legitimate"],
               markeredgewidth=1.6, label=f"n < {SMALL_N_MARK} (широкий доверительный интервал)"),
    ], loc="upper left", frameon=False, fontsize=9)

    # Подписи: крупнейшие по числу фрода + самые «перекошенные» редкие и крупные
    pick = list(g.head(6).index)
    pick += list(g[g["small_n"]].sort_values("lift", ascending=False).head(3).index)
    pick += list(g[~g["small_n"]].sort_values("lift", ascending=False).head(3).index)
    pick = list(dict.fromkeys(pick))
    _annotate_no_overlap(ax, [(g.loc[nm, "n"], y[nm], _short(nm)) for nm in pick])

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "mcc_volume_vs_fraud.png")
    plt.close()

    cols = ["mcc_codes", "n", "fraud", "fraud_rate_pct", "ci_low_pct", "ci_high_pct", "lift",
            "expected_fraud", "share_of_fraud_pct", "share_of_n_pct", "small_n"]
    g[cols].to_csv(OUTPUT_DIR / "mcc_volume_vs_fraud.csv")
    print("  Сохранено: mcc_volume_vs_fraud.png, mcc_volume_vs_fraud.csv")


# =============================================================================
# 15. ПОМЕСЯЧНЫЙ ФРОД В РАЗРЕЗЕ MCC-КАТЕГОРИЙ
# =============================================================================

def mcc_fraud_over_time_stacked(df: pd.DataFrame, top_n: int = MCC_STACK_TOP_N) -> None:
    """
    Верхняя панель: число случаев фрода по месяцам, столбцы разбиты по MCC
    (top_n категорий по общему числу фрода + «остальные»).
    Нижняя панель: структура фрода по категориям (%), только для месяцев,
    где фрода не меньше MIN_FRAUD_FOR_SHARE.
    Серые зоны — месяцы без фрода (по всем категориям сразу).

    Вопросы к графику: исчезает ли фрод в нулевых блоках во всех категориях
    одновременно (тогда это общий эффект разметки/данных, а не динамика
    отдельных категорий) и меняется ли структура фрода между train и test.
    """
    print("\n[STEP 15] Помесячный фрод в разрезе MCC-категорий...")

    fr = df[df["is_fraud"] == 1]
    top = fr["mcc_description"].value_counts().head(top_n).index.tolist()
    cat = fr["mcc_description"].where(fr["mcc_description"].isin(top), MCC_OTHER_LABEL)
    month = fr["date"].dt.to_period("M")
    pivot = pd.crosstab(month, cat)

    all_months = pd.period_range(df["date"].min().to_period("M"),
                                 df["date"].max().to_period("M"), freq="M")
    pivot = pivot.reindex(all_months, fill_value=0)
    cols = top + ([MCC_OTHER_LABEL] if MCC_OTHER_LABEL in pivot.columns else [])
    pivot = pivot.reindex(columns=cols, fill_value=0)

    totals = pivot.sum(axis=1)
    tx_months = set(df["date"].dt.to_period("M").unique())
    zero_months = [p for p in pivot.index if p in tx_months and totals[p] == 0]
    blocks = _contiguous_blocks(zero_months)

    colors = {c: MCC_STACK_COLORS[i] for i, c in enumerate(top)}
    colors[MCC_OTHER_LABEL] = MCC_OTHER_COLOR
    ts = pivot.index.to_timestamp()

    # Структура фрода: train против test
    is_test = ts >= TEST_START_DATE
    comp = pd.DataFrame({"train_fraud": pivot.loc[~is_test].sum(),
                         "test_fraud": pivot.loc[is_test].sum()})
    comp["train_share_pct"] = comp["train_fraud"] / comp["train_fraud"].sum() * 100
    comp["test_share_pct"] = comp["test_fraud"] / comp["test_fraud"].sum() * 100
    comp["change_pp"] = comp["test_share_pct"] - comp["train_share_pct"]
    print("  Структура фрода по категориям, train (до 2018) и test (с 2018), %:")
    print(comp[["train_share_pct", "test_share_pct", "change_pp"]].round(1).to_string())

    # ---- график ----
    fig, axes = plt.subplots(2, 1, figsize=(14, 9.5), sharex=True)

    bottom = np.zeros(len(pivot))
    for c in pivot.columns:
        axes[0].bar(ts, pivot[c].values, bottom=bottom, width=20, color=colors[c],
                    edgecolor="white", linewidth=0.4, label=_short(c, 40))
        bottom += pivot[c].values
    axes[0].set_title("Выявленный фрод по месяцам, разбивка по MCC-категориям", loc="left")
    axes[0].set_ylabel("Случаев фрода в месяц")

    enough = totals.values >= MIN_FRAUD_FOR_SHARE
    shares = pivot.div(totals.replace(0, np.nan), axis=0) * 100
    bottom = np.zeros(len(pivot))
    for c in pivot.columns:
        vals = np.where(enough, shares[c].fillna(0).values, 0.0)
        axes[1].bar(ts, vals, bottom=bottom, width=20, color=colors[c],
                    edgecolor="white", linewidth=0.4)
        bottom += vals
    axes[1].set_ylim(0, 100)
    axes[1].set_title(f"Структура фрода по категориям, % (только месяцы с ≥ {MIN_FRAUD_FOR_SHARE} случаев фрода)",
                      loc="left")
    axes[1].set_ylabel("Доля в фроде месяца, %")
    axes[1].xaxis.set_major_locator(mdates.YearLocator())
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[1].set_xlabel("Месяц")

    _shade_blocks(axes, blocks)

    handles, labels = axes[0].get_legend_handles_labels()
    if blocks:
        handles.append(Patch(facecolor=ZERO_MONTH_COLOR, alpha=0.25))
        labels.append("месяцы без выявленного фрода")
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9)
    plt.tight_layout(rect=(0, 0.09, 1, 1))
    plt.savefig(OUTPUT_DIR / "mcc_fraud_over_time_stacked.png")
    plt.close()

    pivot.rename_axis("month").to_csv(OUTPUT_DIR / "mcc_fraud_over_time_stacked.csv")
    comp.rename_axis("mcc_description").to_csv(OUTPUT_DIR / "mcc_fraud_share_train_vs_test.csv")
    print("  Сохранено: mcc_fraud_over_time_stacked.png, mcc_fraud_over_time_stacked.csv, "
          "mcc_fraud_share_train_vs_test.csv")


# =============================================================================
# 16. MCC И СПОСОБ ОПЛАТЫ: ОБЪЯСНЯЕТ ЛИ КАНАЛ РИСК КАТЕГОРИИ
# =============================================================================

def mcc_by_channel(df: pd.DataFrame) -> None:
    """
    Проверка гипотезы: «риск MCC-категории — это в основном риск онлайн-канала».

    Для каждой категории считается ожидаемое число фрода двумя способами:
      - по средней доле фрода на всех транзакциях  -> лифт без поправки;
      - по доле фрода в каждом способе оплаты (Online / Chip / Swipe) с учётом
        того, как операции категории распределены по способам -> лифт
        с поправкой на канал.
    Если лифт с поправкой заметно ниже лифта без поправки, риск категории
    объясняется её каналом; если нет — категория рискованна и внутри канала.
    """
    print("\n[STEP 16] MCC и способ оплаты...")

    chans = {"Online Transaction": "online", "Chip Transaction": "chip", "Swipe Transaction": "swipe"}
    d = df[["mcc_description", "use_chip", "is_fraud"]].copy()
    d["ch"] = d["use_chip"].map(chans)
    d = d.dropna(subset=["ch", "mcc_description"])

    rate_ch = d.groupby("ch")["is_fraud"].mean()
    print("  Доля фрода по способам оплаты: "
          + ", ".join(f"{c} {rate_ch[c]:.3%}" for c in chans.values() if c in rate_ch.index))

    cnt = (d.groupby(["mcc_description", "ch"])
             .agg(n=("is_fraud", "size"), fraud=("is_fraud", "sum"))
             .unstack("ch", fill_value=0))
    cnt.columns = [f"{a}_{b}" for a, b in cnt.columns]
    for c in chans.values():
        for k in ("n", "fraud"):
            if f"{k}_{c}" not in cnt.columns:
                cnt[f"{k}_{c}"] = 0

    out = pd.DataFrame(index=cnt.index)
    out["n"] = sum(cnt[f"n_{c}"] for c in chans.values())
    out["fraud"] = sum(cnt[f"fraud_{c}"] for c in chans.values())
    avg = out["fraud"].sum() / out["n"].sum()
    out["small_n"] = out["n"] < SMALL_N_MARK
    out["online_share_pct"] = cnt["n_online"] / out["n"] * 100
    out["fraud_rate_pct"] = out["fraud"] / out["n"] * 100
    n_off = cnt["n_chip"] + cnt["n_swipe"]
    out["fraud_rate_online_pct"] = np.where(cnt["n_online"] > 0, cnt["fraud_online"] / cnt["n_online"].replace(0, np.nan) * 100, np.nan)
    out["fraud_rate_offline_pct"] = np.where(n_off > 0, (cnt["fraud_chip"] + cnt["fraud_swipe"]) / n_off.replace(0, np.nan) * 100, np.nan)
    exp_channel = sum(cnt[f"n_{c}"] * rate_ch.get(c, 0.0) for c in chans.values())
    out["lift_raw"] = out["fraud"] / (out["n"] * avg)
    out["lift_channel_adj"] = out["fraud"] / exp_channel
    out = pd.concat([out, cnt], axis=1).sort_values("fraud", ascending=False)

    total_fraud = out["fraud"].sum()
    risky_raw = out[out["lift_raw"] >= LIFT_THRESHOLD]
    risky_adj = out[out["lift_channel_adj"] >= LIFT_THRESHOLD]
    rho = out["online_share_pct"].corr(out["fraud_rate_pct"], method="spearman")
    print(f"  Корреляция Спирмена: доля Online в категории ↔ доля фрода в категории: {rho:.2f}")
    print(f"  Категорий с лифтом >= {LIFT_THRESHOLD:g} без поправки: {len(risky_raw)} "
          f"({risky_raw['fraud'].sum() / total_fraud:.1%} фрода)")
    print(f"  Категорий с лифтом >= {LIFT_THRESHOLD:g} после поправки на способ оплаты: {len(risky_adj)} "
          f"({risky_adj['fraud'].sum() / total_fraud:.1%} фрода)")
    print(f"  Остаются рискованными после поправки из рискованных без неё: "
          f"{len(risky_raw.index.intersection(risky_adj.index))} из {len(risky_raw)}")

    # ---- график ----
    pos = out[out["fraud"] > 0]
    n_zero = int((out["fraud"] == 0).sum())
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.6))

    def _scatter(ax, data, xcol, ycol):
        big, small = data[~data["small_n"]], data[data["small_n"]]
        ax.scatter(big[xcol], big[ycol], s=34, color=PALETTE["legitimate"],
                   edgecolors="white", linewidths=0.8, zorder=3)
        ax.scatter(small[xcol], small[ycol], s=40, facecolors="white",
                   edgecolors=PALETTE["legitimate"], linewidths=1.6, zorder=3)

    # Левая панель: доля Online в категории и доля фрода
    ax = axes[0]
    _scatter(ax, pos, "online_share_pct", "fraud_rate_pct")
    ax.axhline(avg * 100, color="#9A9A9A", lw=1, ls="--", zorder=1)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Доля онлайн-операций в категории, %")
    ax.set_ylabel("Доля фрода в категории, % (лог. шкала)")
    ax.set_title("Онлайн-доля категории и доля фрода", loc="left")
    ax.grid(True, which="major", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    pick = list(pos.sort_values("lift_raw", ascending=False).head(6).index)
    pick += list(pos.sort_values("fraud", ascending=False).head(3).index)
    _annotate_no_overlap(ax, [(pos.loc[nm, "online_share_pct"], pos.loc[nm, "fraud_rate_pct"], _short(nm, 28))
                              for nm in dict.fromkeys(pick)])

    # Правая панель: лифт без поправки и с поправкой на канал
    ax = axes[1]
    _scatter(ax, pos, "lift_raw", "lift_channel_adj")
    lo = min(pos["lift_raw"].min(), pos["lift_channel_adj"].min()) * 0.7
    hi = max(pos["lift_raw"].max(), pos["lift_channel_adj"].max()) * 1.5
    ax.plot([lo, hi], [lo, hi], color="#9A9A9A", lw=1, ls="--", zorder=1)
    ax.axvline(LIFT_THRESHOLD, color="#9A9A9A", lw=1, ls=":", zorder=1)
    ax.axhline(LIFT_THRESHOLD, color="#9A9A9A", lw=1, ls=":", zorder=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Лифт без поправки (фрод / ожидаемый по средней доле)")
    ax.set_ylabel("Лифт с поправкой на способ оплаты")
    ax.set_title("Объясняется ли риск категории способом оплаты", loc="left")
    ax.grid(True, which="major", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    pick = list(pos.sort_values("lift_raw", ascending=False).head(6).index)
    pick += list(pos.sort_values("fraud", ascending=False).head(4).index)
    _annotate_no_overlap(ax, [(pos.loc[nm, "lift_raw"], pos.loc[nm, "lift_channel_adj"], _short(nm, 28))
                              for nm in dict.fromkeys(pick)])
    ax.text(0.98, 0.03, "ниже диагонали — риск объясняется способом оплаты;\n"
                        "на диагонали — категория рискованна и внутри канала",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color="#555555")

    fig.suptitle(f"MCC и способ оплаты (категорий без фрода не показано: {n_zero}; "
                 f"пустые маркеры — n < {SMALL_N_MARK})", fontsize=12)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "mcc_by_channel.png")
    plt.close()

    out.rename_axis("mcc_description").to_csv(OUTPUT_DIR / "mcc_by_channel.csv")
    print("  Сохранено: mcc_by_channel.png, mcc_by_channel.csv")


# =============================================================================
# 17. ПРИЗНАК errors И ФРОД
# =============================================================================

NO_ERROR_LABEL = "(нет ошибки)"


def _rate_table(d: pd.DataFrame, by, avg: float, total_fraud: float) -> pd.DataFrame:
    """Группировка: n, fraud, доля фрода (%), CI Уилсона (%), lift к средней, доля всего фрода."""
    t = d.groupby(by).agg(n=("is_fraud", "size"), fraud=("is_fraud", "sum"))
    lo, hi = wilson_ci(t["fraud"], t["n"])
    t["fraud_rate_pct"] = t["fraud"] / t["n"] * 100
    t["ci_low_pct"] = np.clip(lo * 100, 0, None)
    t["ci_high_pct"] = hi * 100
    t["lift"] = t["fraud_rate_pct"] / (avg * 100)
    t["share_of_fraud_pct"] = t["fraud"] / total_fraud * 100
    t["small_n"] = t["n"] < SMALL_N_MARK
    return t


def errors_vs_fraud(df: pd.DataFrame) -> None:
    """
    Связь признака errors с фродом.

    Пропуск в errors означает «ошибки не было», а не потерю данных, поэтому
    записи без ошибки образуют базовую группу. Значение errors может быть
    составным (несколько ошибок через запятую): считаем и по строке целиком,
    и по отдельным типам ошибок (запись с двумя ошибками входит в оба типа).

    Проверяется:
      - уровень фрода у записей с ошибкой и без неё;
      - уровень фрода по значениям и по типам ошибок (CI Уилсона, lift);
      - те же значения в разрезе способа оплаты (ошибка может быть просто
        признаком канала, а не самостоятельным сигналом);
      - стабильность по годам и наличие ошибок в месяцах без фрода.
    """
    print("\n[STEP 17] Признак errors и фрод...")

    if "errors" not in df.columns:
        print("  Столбца errors нет — шаг пропущен.")
        return

    chans = {"Online Transaction": "online", "Chip Transaction": "chip", "Swipe Transaction": "swipe"}
    d = df[["date", "errors", "use_chip", "is_fraud"]].copy()
    d["has_error"] = d["errors"].notna()
    d["err_raw"] = d["errors"].fillna(NO_ERROR_LABEL).astype(str).str.strip()
    d["ch"] = d["use_chip"].map(chans)
    d["year"] = d["date"].dt.year

    n_all = len(d)
    n_err = int(d["has_error"].sum())
    if n_err == 0:
        print("  Непустых значений errors нет — шаг пропущен.")
        return

    total_fraud = float(d["is_fraud"].sum())
    avg = total_fraud / n_all

    # ---- 1. С ошибкой и без ошибки ----
    grp = _rate_table(d, "has_error", avg, total_fraud)
    r_no, r_yes = grp.loc[False, "fraud_rate_pct"], grp.loc[True, "fraud_rate_pct"]
    print(f"  Записей с ошибкой: {n_err:,} ({n_err / n_all:.2%}); без ошибки: {n_all - n_err:,}")
    print(f"  Доля фрода без ошибки: {r_no:.3f}% "
          f"[{grp.loc[False, 'ci_low_pct']:.3f}; {grp.loc[False, 'ci_high_pct']:.3f}]")
    print(f"  Доля фрода с ошибкой : {r_yes:.3f}% "
          f"[{grp.loc[True, 'ci_low_pct']:.3f}; {grp.loc[True, 'ci_high_pct']:.3f}] "
          f"(фрода всего {int(grp.loc[True, 'fraud']):,}, "
          f"{grp.loc[True, 'share_of_fraud_pct']:.2f}% от всего фрода)")
    grp.rename(index={False: "без ошибки", True: "с ошибкой"}).rename_axis("group") \
       .to_csv(OUTPUT_DIR / "errors_fraud_overall.csv")

    # ---- 2. По значениям (строка целиком) и по типам ошибок ----
    by_value = _rate_table(d, "err_raw", avg, total_fraud).sort_values("n", ascending=False)
    by_value.rename_axis("errors").to_csv(OUTPUT_DIR / "errors_fraud_by_value.csv")

    comp = d.loc[d["has_error"], ["err_raw", "ch", "year", "is_fraud"]].copy()
    comp["error_type"] = comp["err_raw"].str.split(",")
    comp = comp.explode("error_type")
    comp["error_type"] = comp["error_type"].str.strip()
    n_multi = int(d.loc[d["has_error"], "err_raw"].str.contains(",").sum())
    by_type = _rate_table(comp, "error_type", avg, total_fraud).sort_values("n", ascending=False)
    by_type.rename_axis("error_type").to_csv(OUTPUT_DIR / "errors_fraud_by_type.csv")

    print(f"  Уникальных значений: {d.loc[d['has_error'], 'err_raw'].nunique()}; "
          f"составных (несколько ошибок): {n_multi:,} записей; "
          f"отдельных типов ошибок: {len(by_type)}")
    print(f"  Средняя доля фрода по датасету: {avg * 100:.3f}%")
    print("  Типы ошибок (по числу записей):")
    show = by_type.head(12)
    for name, r in show.iterrows():
        mark = "*" if r["small_n"] else " "
        print(f"   {mark}{name:<28} n={int(r['n']):>8,}  фрод={int(r['fraud']):>6,}  "
              f"{r['fraud_rate_pct']:6.3f}% [{r['ci_low_pct']:.3f}; {r['ci_high_pct']:.3f}]  lift={r['lift']:.2f}")
    sig = by_type[by_type["ci_low_pct"] > avg * 100]
    print(f"  Типов ошибок, у которых нижняя граница CI выше средней доли фрода: {len(sig)}"
          + (f" -> {', '.join(sig.index)}" if len(sig) else ""))
    print("  (* — n < %d; запись с несколькими ошибками учтена в каждом типе)" % SMALL_N_MARK)

    # ---- 3. В разрезе способа оплаты ----
    noerr = d[~d["has_error"]].dropna(subset=["ch"])
    noerr_rate = noerr.groupby("ch")["is_fraud"].mean() * 100
    witherr = d[d["has_error"]].dropna(subset=["ch"])
    print("  По способам оплаты (доля фрода, %): без ошибки / с ошибкой (n с ошибкой)")
    for c in chans.values():
        w = witherr[witherr["ch"] == c]
        if len(w):
            print(f"    {c:<7} {noerr_rate.get(c, float('nan')):6.3f} / {w['is_fraud'].mean() * 100:6.3f}  (n={len(w):,})")
        else:
            print(f"    {c:<7} {noerr_rate.get(c, float('nan')):6.3f} / —  (ошибок нет)")

    by_ch = _rate_table(comp.dropna(subset=["ch"]), ["error_type", "ch"], avg, total_fraud)
    by_ch["noerr_rate_same_channel_pct"] = by_ch.index.get_level_values("ch").map(noerr_rate)
    by_ch["lift_vs_noerr_same_channel"] = np.where(
        by_ch["noerr_rate_same_channel_pct"] > 0,
        by_ch["fraud_rate_pct"] / by_ch["noerr_rate_same_channel_pct"], np.nan)
    by_ch.to_csv(OUTPUT_DIR / "errors_fraud_by_channel.csv")

    # ---- 4. По годам и месяцы без фрода ----
    all_years = sorted(d["year"].dropna().unique())
    y_err = _rate_table(d[d["has_error"]], "year", avg, total_fraud).reindex(all_years)
    y_no = _rate_table(d[~d["has_error"]], "year", avg, total_fraud).reindex(all_years)
    yearly = pd.DataFrame({
        "n_error": y_err["n"].fillna(0).astype(int), "fraud_error": y_err["fraud"].fillna(0).astype(int),
        "rate_error_pct": y_err["fraud_rate_pct"], "ci_low_error_pct": y_err["ci_low_pct"],
        "ci_high_error_pct": y_err["ci_high_pct"],
        "n_no_error": y_no["n"].fillna(0).astype(int), "fraud_no_error": y_no["fraud"].fillna(0).astype(int),
        "rate_no_error_pct": y_no["fraud_rate_pct"],
    })
    yearly["share_with_error_pct"] = yearly["n_error"] / (yearly["n_error"] + yearly["n_no_error"]) * 100
    yearly.rename_axis("year").to_csv(OUTPUT_DIR / "errors_fraud_by_year.csv")

    month = d["date"].dt.to_period("M")
    fraud_by_month = d.groupby(month)["is_fraud"].sum()
    zero_months = fraud_by_month[fraud_by_month == 0].index
    in_zero = month.isin(zero_months)
    print(f"  Месяцев без фрода: {len(zero_months)}; доля всех записей в них: {in_zero.mean():.1%}; "
          f"доля записей с ошибкой в них: {in_zero[d['has_error']].mean():.1%}")
    print("  Доля фрода с ошибкой / без ошибки по годам: "
          + "; ".join(f"{int(y)}: "
                      + (f"{r['rate_error_pct']:.3f}" if r["n_error"] > 0 else "—")
                      + f" / {r['rate_no_error_pct']:.3f}"
                      for y, r in yearly.iterrows()))

    # ---- график ----
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.8), gridspec_kw={"width_ratios": [1.25, 1]})

    # Левая панель: доля фрода по типам ошибок, доверительные интервалы
    ax = axes[0]
    t = by_type.sort_values("fraud_rate_pct", ascending=True)
    ypos = np.arange(len(t))
    xerr = np.vstack([(t["fraud_rate_pct"] - t["ci_low_pct"]).clip(lower=0),
                      (t["ci_high_pct"] - t["fraud_rate_pct"]).clip(lower=0)])
    ax.errorbar(t["fraud_rate_pct"], ypos, xerr=xerr, fmt="none",
                ecolor="#9A9A9A", elinewidth=1.2, capsize=2.5, zorder=2)
    big, small = ~t["small_n"].values, t["small_n"].values
    ax.scatter(t["fraud_rate_pct"][big], ypos[big], s=46, color=PALETTE["fraud"],
               edgecolors="white", linewidths=0.8, zorder=3)
    ax.scatter(t["fraud_rate_pct"][small], ypos[small], s=50, facecolors="white",
               edgecolors=PALETTE["fraud"], linewidths=1.6, zorder=3)
    ax.axvline(r_no, color=PALETTE["legitimate"], lw=1.4, ls="--", zorder=1,
               label=f"Записи без ошибки: {r_no:.3f}%")
    ax.axvline(avg * 100, color="#9A9A9A", lw=1.2, ls=":", zorder=1,
               label=f"Среднее по датасету: {avg * 100:.3f}%")
    ax.set_yticks(ypos)
    ax.set_yticklabels([f"{_short(nm, 30)}  (n={int(n):,})" for nm, n in zip(t.index, t["n"])], fontsize=9)
    # symlog: ниже 0.05% шкала линейная (там помещается ноль), выше — логарифмическая,
    # чтобы один экстремальный тип ошибки не сжимал остальные в точку
    ax.set_xscale("symlog", linthresh=0.05, linscale=0.5)
    xmax = max(t["ci_high_pct"].max(), r_no, avg * 100) * 1.3
    ax.set_xlim(0, xmax)
    ticks = [v for v in (0, 0.05, 0.1, 0.3, 1, 3, 10, 30, 100) if v <= xmax]
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Доля фрода, % (шкала symlog; отрезок — 95% CI Уилсона)")
    ax.set_title("Доля фрода по типам ошибок", loc="left")
    ax.grid(True, axis="x", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=9, frameon=False)

    # Правая панель: по годам — с ошибкой и без ошибки
    ax = axes[1]
    xs = np.arange(len(all_years))
    ax.plot(xs, yearly["rate_no_error_pct"], color=PALETTE["legitimate"], lw=2, marker="o", ms=5,
            label="Записи без ошибки", zorder=3)
    ok = yearly["n_error"] > 0
    yerr = np.vstack([(yearly["rate_error_pct"] - yearly["ci_low_error_pct"]).clip(lower=0).fillna(0),
                      (yearly["ci_high_error_pct"] - yearly["rate_error_pct"]).clip(lower=0).fillna(0)])
    ax.errorbar(xs[ok.values], yearly["rate_error_pct"][ok].values,
                yerr=yerr[:, ok.values], color=PALETTE["fraud"], lw=2, marker="o", ms=5,
                capsize=2.5, elinewidth=1.2, label="Записи с ошибкой", zorder=3)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{int(y)}\n{n / 1000:.1f} тыс." for y, n in zip(all_years, yearly["n_error"])], fontsize=8)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Год (под годом — число записей с ошибкой)")
    ax.set_ylabel("Доля фрода, %")
    ax.set_title("Доля фрода по годам", loc="left")
    ax.grid(True, axis="y", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=9, frameon=False)

    fig.suptitle(f"Признак errors и фрод (пустые маркеры — n < {SMALL_N_MARK})", fontsize=12)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "errors_vs_fraud.png")
    plt.close()

    print("  Сохранено: errors_vs_fraud.png, errors_fraud_overall.csv, errors_fraud_by_value.csv, "
          "errors_fraud_by_type.csv, errors_fraud_by_channel.csv, errors_fraud_by_year.csv")


# =============================================================================
# 18. ПРОВЕРКА СТАТИЧНОСТИ АТРИБУТОВ КЛИЕНТОВ И КАРТ
# =============================================================================

def _month_year_to_ts(series: pd.Series) -> pd.Series:
    """'MM/YYYY' -> Timestamp начала месяца. Парсятся только уникальные значения."""
    mapping = {u: pd.to_datetime(u, format="%m/%Y", errors="coerce") for u in series.dropna().unique()}
    return series.map(mapping)


def static_attributes_check(df: pd.DataFrame) -> None:
    """
    Проверяет, что атрибуты клиентов и карт — это один снимок, а не данные на
    момент транзакции.

    В users_data.csv одна строка на клиента, в cards_data.csv — одна на карту,
    поэтому после объединения каждому клиенту (карте) во всех его транзакциях
    присваивается одно и то же значение. Проверяется:
      - уникальность ключей и согласованность таблиц;
      - на какой год указан возраст (current_age + birth_year);
      - совпадает ли num_credit_cards с реальным числом карт клиента;
      - что хранится ровно по одному значению возраста на клиента;
      - доля транзакций до открытия счёта карты и после окончания её срока.
    """
    print("\n[STEP 18] Проверка статичности атрибутов клиентов и карт...")
    users = pd.read_csv(USERS_PATH)
    cards = pd.read_csv(CARDS_PATH)
    rows = []

    def add(check, value, note=""):
        rows.append({"check": check, "value": value, "note": note})
        print(f"  {check}: {value}" + (f"  ({note})" if note else ""))

    # 1. Ключи
    add("users: строк / уникальных id", f"{len(users)} / {users['id'].nunique()}",
        "одна строка на клиента" if users["id"].is_unique else "ЕСТЬ ДУБЛИ id")
    add("cards: строк / уникальных id", f"{len(cards)} / {cards['id'].nunique()}",
        "одна строка на карту" if cards["id"].is_unique else "ЕСТЬ ДУБЛИ id")
    add("cards.client_id отсутствует в users", int((~cards["client_id"].isin(users["id"])).sum()))

    # 2. На какой год указан возраст
    snap = (users["current_age"] + users["birth_year"]).value_counts().sort_index()
    shown = ", ".join(f"{int(k)}: {int(v)}" for k, v in snap.head(10).items()) + (" …" if len(snap) > 10 else "")
    add("current_age + birth_year (значение: клиентов)", shown, "это год, на который указан возраст")
    snap_year = int(snap.idxmax())

    # 3. num_credit_cards против реального числа карт
    real = cards.groupby("client_id").size().reindex(users["id"]).fillna(0).to_numpy()
    add("num_credit_cards == число карт клиента в cards", f"{(users['num_credit_cards'].to_numpy() == real).mean():.1%} клиентов")

    # 4. В объединённом наборе: одно значение возраста на клиента
    max_distinct = int(df.groupby("client_id")["user_current_age"].nunique().max())
    add("макс. число различных значений current_age у одного клиента в транзакциях", max_distinct)

    # 5. Возраст на момент транзакции и снимок
    tx_year = df["date"].dt.year
    gap = snap_year - tx_year
    add(f"разница между годом снимка ({snap_year}) и годом транзакции, лет",
        f"среднее {gap.mean():.1f}, максимум {int(gap.max())}",
        "насколько значение current_age отличается от возраста на момент транзакции")
    add("транзакций, где снимок «из будущего» на 5 и более лет", f"{(gap >= 5).mean():.1%}")

    # 6. Транзакции до открытия счёта и после окончания срока карты
    if {"card_acct_open_date", "card_expires"}.issubset(df.columns):
        open_ts = _month_year_to_ts(df["card_acct_open_date"])
        exp_end = _month_year_to_ts(df["card_expires"]) + pd.offsets.MonthEnd(0) + pd.Timedelta(days=1)
        n_before = int((df["date"] < open_ts).sum())
        n_after = int((df["date"] >= exp_end).sum())
        add("транзакций до месяца открытия счёта карты", f"{n_before:,} ({n_before / len(df):.2%})")
        add("транзакций после окончания срока действия карты", f"{n_after:,} ({n_after / len(df):.2%})")

    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "static_attributes_check.csv", index=False)
    print("  Сохранено: static_attributes_check.csv")


# =============================================================================
# 19. ВОЗРАСТ КЛИЕНТА И ФРОД
# =============================================================================

# Возрастные группы: левая граница включена, правая нет ([0, 25), [25, 35), ...).
AGE_BINS = [0, 25, 35, 45, 55, 65, 200]
AGE_LABELS = ["<25", "25–34", "35–44", "45–54", "55–64", "65+"]


def _age_at_transaction(df: pd.DataFrame) -> pd.Series:
    """
    Полных лет клиента на дату транзакции: год транзакции - год рождения, минус
    один год, если день рождения в этом году ещё не наступил (учитывается месяц).

    user_current_age использовать нельзя: это возраст на момент выгрузки датасета
    (current_age + birth_year = 2019/2020, см. STEP 18), для старых транзакций он
    завышен. birth_year - реальный факт и от даты транзакции не зависит.
    """
    tx_year = df["date"].dt.year
    tx_month = df["date"].dt.month
    return tx_year - df["user_birth_year"] - (tx_month < df["user_birth_month"]).astype(int)


def age_vs_fraud(df: pd.DataFrame) -> None:
    """
    Гипотеза: основная часть фрода приходится на клиентов определённого возраста.

    Возраст считается на момент транзакции. Для каждой возрастной группы:
      - доля всех транзакций и доля всего фрода (если они близки, возраст фрод
        не различает; гипотеза «основная часть фрода» относится именно к доле фрода);
      - fraud rate и lift относительно общего fraud rate;
      - fraud rate по годам (стабильность эффекта во времени).
    Отдельно проверяется концентрация фрода на небольшом числе клиентов: иначе
    «возрастной эффект» может оказаться несколькими пострадавшими клиентами.
    """
    print("\n[STEP 19] Фрод и возраст клиента на момент транзакции...")

    if not {"user_birth_year", "user_birth_month"}.issubset(df.columns):
        print("  [WARN] нет столбцов user_birth_year / user_birth_month — шаг пропущен")
        return

    age = _age_at_transaction(df)
    valid = age.notna()
    group = pd.cut(age, bins=AGE_BINS, labels=AGE_LABELS, right=False)
    y = df["is_fraud"]

    total_n = int(valid.sum())
    total_fraud = int(y[valid].sum())
    overall_rate = total_fraud / total_n

    rows = []

    def add(check, value, note=""):
        rows.append({"check": check, "value": value, "note": note})
        print(f"  {check}: {value}" + (f"  ({note})" if note else ""))

    # --- Контроль расчёта возраста ---
    add("транзакций с известным возрастом", f"{total_n:,} из {len(df):,}")
    add("возраст на момент транзакции: мин / медиана / макс",
        f"{age.min():.0f} / {age.median():.0f} / {age.max():.0f}")
    n_minor = int((age < 18).sum())
    add("транзакций при возрасте клиента младше 18 лет", f"{n_minor:,} ({n_minor / total_n:.2%})",
        "возраст рассчитан по birth_year, user_current_age не используется")
    if "user_current_age" in df.columns:
        diff = df["user_current_age"] - age
        add("user_current_age минус возраст на момент транзакции, лет",
            f"среднее {diff.mean():.1f}, максимум {diff.max():.0f}",
            "насколько user_current_age завышает возраст")

    # --- Таблица по возрастным группам ---
    tab = (
        pd.DataFrame({"age_group": group[valid], "is_fraud": y[valid]})
        .groupby("age_group", observed=False)["is_fraud"]
        .agg(fraud="sum", n="count")
        .reset_index()
    )
    tab["age_group"] = tab["age_group"].astype(str)
    tab["share_tx"] = tab["n"] / tab["n"].sum()
    tab["share_fraud"] = tab["fraud"] / tab["fraud"].sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        tab["fraud_rate"] = tab["fraud"] / tab["n"]
        tab["lift"] = tab["fraud_rate"] / overall_rate
        tab["ci_low"], tab["ci_high"] = wilson_ci(tab["fraud"], tab["n"])
    tab["ci_low"] = tab["ci_low"].clip(lower=0)
    tab.to_csv(OUTPUT_DIR / "age_fraud_by_group.csv", index=False)

    print(f"\n  Общий fraud rate: {overall_rate:.4%}")
    print(f"  {'группа':<8}{'транзакций':>13}{'доля tx':>9}{'фрод':>8}{'доля фрода':>12}{'fraud rate':>12}{'lift':>7}")
    for _, r in tab.iterrows():
        print(f"  {r['age_group']:<8}{int(r['n']):>13,}{r['share_tx']:>9.1%}{int(r['fraud']):>8,}"
              f"{r['share_fraud']:>12.1%}{r['fraud_rate']:>12.4%}{r['lift']:>7.2f}")

    # --- Fraud rate по годам ---
    by_year = (
        pd.DataFrame({"year": df["date"].dt.year[valid], "age_group": group[valid], "is_fraud": y[valid]})
        .groupby(["year", "age_group"], observed=False)["is_fraud"]
        .agg(fraud="sum", n="count")
        .reset_index()
    )
    by_year["age_group"] = by_year["age_group"].astype(str)
    by_year["fraud_rate"] = by_year["fraud"] / by_year["n"].replace(0, np.nan)

    # Lift с поправкой на календарь: ожидаемое число фродов группы считается по
    # общему fraud rate каждого года. Так отделяется влияние возраста от того, что
    # молодые клиенты чаще встречаются в ранних годах, а fraud rate по годам разный.
    year_total = by_year.groupby("year")[["fraud", "n"]].sum()
    year_rate = year_total["fraud"] / year_total["n"]
    by_year["expected_by_year_rate"] = by_year["n"] * by_year["year"].map(year_rate)
    adj = by_year.groupby("age_group")[["fraud", "expected_by_year_rate"]].sum()
    tab["lift_calendar_adjusted"] = tab["age_group"].map(adj["fraud"] / adj["expected_by_year_rate"])
    tab.to_csv(OUTPUT_DIR / "age_fraud_by_group.csv", index=False)
    by_year.to_csv(OUTPUT_DIR / "age_fraud_by_group_year.csv", index=False)
    print("  Lift с поправкой на календарь (ожидание по fraud rate каждого года): " +
          ", ".join(f"{r['age_group']}: {r['lift_calendar_adjusted']:.2f}" for _, r in tab.iterrows()))

    # --- Концентрация фрода на клиентах ---
    per_client = (
        df.groupby("client_id")["is_fraud"].agg(fraud="sum", n="count")
        .sort_values(["fraud", "n"], ascending=[False, True])
    )
    n_clients = len(per_client)
    c_fraud = per_client["fraud"].to_numpy()
    c_n = per_client["n"].to_numpy()
    cum_clients = np.arange(1, n_clients + 1) / n_clients
    cum_fraud = np.cumsum(c_fraud) / c_fraud.sum()
    cum_tx = np.cumsum(c_n) / c_n.sum()

    n_with_fraud = int((c_fraud > 0).sum())
    add("клиентов всего / с хотя бы одним фродом", f"{n_clients:,} / {n_with_fraud:,} ({n_with_fraud / n_clients:.1%})")
    add("клиентов с 5 и более фродами", f"{int((c_fraud >= 5).sum()):,}")
    for pct in (1, 5, 10):
        k = max(1, int(round(n_clients * pct / 100)))
        add(f"топ-{pct}% клиентов по числу фродов ({k} клиентов): доля фрода / доля транзакций",
            f"{cum_fraud[k - 1]:.1%} / {cum_tx[k - 1]:.1%}")
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "age_fraud_checks.csv", index=False)

    # --- График ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    x = np.arange(len(tab))

    ax = axes[0, 0]
    w = 0.38
    ax.bar(x - w / 2, tab["share_tx"] * 100, w, color=PALETTE["legitimate"], label="доля всех транзакций")
    ax.bar(x + w / 2, tab["share_fraud"] * 100, w, color=PALETTE["fraud"], label="доля всего фрода")
    ax.set_xticks(x)
    ax.set_xticklabels(tab["age_group"])
    ax.set_xlabel("Возраст на момент транзакции, лет")
    ax.set_ylabel("%")
    ax.set_title("Доля транзакций и доля фрода по возрастным группам")
    ax.legend(frameon=False)
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)

    ax = axes[0, 1]
    ax.bar(x, tab["fraud_rate"] * 100, color="#8C8C8C")
    ax.axhline(overall_rate * 100, color="black", linestyle="--", linewidth=1,
               label=f"общий fraud rate {overall_rate:.3%}")
    for xi, (rate, lift) in enumerate(zip(tab["fraud_rate"], tab["lift"])):
        if np.isfinite(rate):
            ax.text(xi, rate * 100, f"×{lift:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(tab["age_group"])
    ax.set_xlabel("Возраст на момент транзакции, лет")
    ax.set_ylabel("Fraud rate, %")
    ax.set_title("Fraud rate по возрастным группам (подпись — lift к общему)")
    ax.set_ylim(0, np.nanmax(tab["fraud_rate"]) * 100 * 1.3)
    ax.legend(frameon=False, loc="upper left")
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)

    ax = axes[1, 0]
    colors = plt.cm.viridis(np.linspace(0.05, 0.9, len(AGE_LABELS)))
    for color, lab in zip(colors, AGE_LABELS):
        sub = by_year[(by_year["age_group"] == lab) & (by_year["n"] > 0)]
        ax.plot(sub["year"], sub["fraud_rate"] * 100, marker="o", markersize=4, color=color, label=lab)
    ax.axhline(overall_rate * 100, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Год транзакции")
    ax.set_ylabel("Fraud rate, %")
    ax.set_title("Fraud rate возрастных групп по годам")
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.legend(title="возраст", frameon=False, ncol=2, fontsize=9)
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)

    ax = axes[1, 1]
    ax.plot(cum_clients * 100, cum_fraud * 100, color=PALETTE["fraud"], label="доля фрода")
    ax.plot(cum_clients * 100, cum_tx * 100, color=PALETTE["legitimate"], label="доля транзакций тех же клиентов")
    ax.plot([0, 100], [0, 100], color="gray", linestyle=":", label="равномерное распределение")
    ax.set_xlabel("Клиенты, упорядоченные по числу фродов, % от всех клиентов")
    ax.set_ylabel("Накопленная доля, %")
    ax.set_title("Концентрация фрода на клиентах")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(True, alpha=0.3)

    fig.suptitle("Возраст клиента (на момент транзакции) и фрод", fontsize=13)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "age_vs_fraud.png")
    plt.close()

    print("  Сохранено: age_vs_fraud.png, age_fraud_by_group.csv, age_fraud_by_group_year.csv, age_fraud_checks.csv")


# =============================================================================
# 20. МЕРЧАНТЫ (merchant_id) И ФРОД
# =============================================================================

# Минимум транзакций у мерчанта для списка «самых рискованных» по fraud rate:
# при общем fraud rate 0.15% у мерчанта с 20 транзакциями один фрод даёт 5%.
MERCHANT_MIN_N = 200
# Размеры списков «топ-K мерчантов» и доли «топ-p% мерчантов».
MERCHANT_TOP_K = (10, 100, 1000)
MERCHANT_TOP_PCT = (1, 5, 10)
# Сколько мерчантов выводить в таблицу самых рискованных.
MERCHANT_TOP_LIST = 50
# Число розыгрышей «нулевой» модели (риск определяется только MCC).
MERCHANT_SIM_RUNS = 200
MERCHANT_SIM_SEED = 42
# Границу двух периодов (A и B) для проверки устойчивости задаёт _period_split_year():
# годы области анализа делятся пополам. Это не граница train/test: в области train
# оба периода лежат внутри обучающей выборки.
# Интервалы числа фродов на мерчанта (левая граница включена).
MERCHANT_FRAUD_BINS = [1, 2, 3, 4, 6, 11, 21, 51, 10**12]
MERCHANT_FRAUD_BIN_LABELS = ["1", "2", "3", "4–5", "6–10", "11–20", "21–50", "51+"]


def merchants_vs_fraud(df: pd.DataFrame) -> None:
    """
    Гипотеза: значительная часть фрода идёт в пользу одних и тех же мерчантов
    (есть высокорискованные мерчанты). Используется только merchant_id.

    Проверяется:
      1. Концентрация: какая доля фрода приходится на топ-N мерчантов по числу
         фродов, в сравнении с долей их транзакций.
      2. Объясняется ли концентрация одним MCC. «Нулевая» модель: фрод
         распределяется между мерчантами случайно, но с вероятностью, зависящей
         только от MCC транзакции, причём ставка MCC считается по остальным
         мерчантам этого MCC (без самого мерчанта). Общее число фродов то же,
         MERCHANT_SIM_RUNS розыгрышей. Если реальная концентрация заметно выше, чем в нулевой
         модели, у мерчантов есть собственный риск сверх MCC.
      3. Устойчивость во времени: список мерчантов формируется по одному
         календарному периоду, а качество оценивается на другом. Если риск не
         сохраняется, список мерчантов не обобщается на новые данные.
      4. Список мерчантов с наибольшим fraud rate (при объёме не менее MERCHANT_MIN_N).
    """
    print("\n[STEP 20] Фрод и мерчанты (merchant_id)...")

    if "merchant_id" not in df.columns:
        print("  [WARN] нет столбца merchant_id — шаг пропущен")
        return

    ok = df["merchant_id"].notna().to_numpy()
    m, m_ids = pd.factorize(df["merchant_id"].to_numpy()[ok])
    c, c_ids = pd.factorize(df["mcc"].to_numpy()[ok])
    y = df["is_fraud"].to_numpy()[ok].astype(np.int64)
    year = df["date"].dt.year.to_numpy()[ok]
    n_m, n_c = len(m_ids), len(c_ids)
    rng = np.random.default_rng(MERCHANT_SIM_SEED)

    if not ok.all():
        print(f"  [WARN] транзакций без merchant_id: {int((~ok).sum()):,} — исключены из шага")

    # Пары (мерчант, MCC): нужны для ожидания «по остальным мерчантам того же MCC».
    pair_uniq, pair_inv = np.unique(m.astype(np.int64) * n_c + c, return_inverse=True)
    pair_m, pair_c = pair_uniq // n_c, pair_uniq % n_c
    n_pairs = len(pair_uniq)

    def per_merchant(mask=None):
        """Число транзакций и фродов по каждому мерчанту (в периоде, если задана маска)."""
        mm, yy = (m, y) if mask is None else (m[mask], y[mask])
        return np.bincount(mm, minlength=n_m), np.bincount(mm, weights=yy, minlength=n_m)

    def expected_by_mcc(mask=None):
        """
        Ожидаемое число фродов у каждого мерчанта, если его риск такой же, как у
        ОСТАЛЬНЫХ мерчантов того же MCC. Собственные транзакции мерчанта из
        ставки MCC исключены: иначе крупный мерчант, составляющий большую часть
        своего MCC, сам задаёт «ожидание» и отношение факт/ожидание стремится к 1.
        Если в MCC (в периоде) нет других мерчантов, берётся общий fraud rate.
        """
        inv_s, y_s = (pair_inv, y) if mask is None else (pair_inv[mask], y[mask])
        n_pair = np.bincount(inv_s, minlength=n_pairs).astype(float)
        f_pair = np.bincount(inv_s, weights=y_s, minlength=n_pairs)
        n_mcc = np.bincount(pair_c, weights=n_pair, minlength=n_c)
        f_mcc = np.bincount(pair_c, weights=f_pair, minlength=n_c)
        n_rest = n_mcc[pair_c] - n_pair
        f_rest = f_mcc[pair_c] - f_pair
        p = np.where(n_rest > 0, f_rest / np.maximum(n_rest, 1), f_pair.sum() / max(n_pair.sum(), 1))
        return np.bincount(pair_m, weights=n_pair * p, minlength=n_m)

    def rank_by_fraud(n_arr, f_arr):
        """Порядок мерчантов: больше фродов - выше; при равенстве выше fraud rate."""
        return np.lexsort((-(f_arr / np.maximum(n_arr, 1)), -f_arr))

    n_all, f_all = per_merchant()
    n_tx, F = int(n_all.sum()), int(f_all.sum())
    exp_all = expected_by_mcc()
    summary = []

    def add(metric, value, note=""):
        summary.append({"metric": metric, "value": value, "note": note})
        print(f"  {metric}: {value}" + (f"  ({note})" if note else ""))

    # --- Общие характеристики ---
    n_fraud_m = int((f_all > 0).sum())
    add("мерчантов всего", f"{n_m:,}")
    add("транзакций на мерчанта: среднее / медиана / максимум",
        f"{n_all.mean():.0f} / {np.median(n_all):.0f} / {int(n_all.max()):,}")
    add("мерчантов хотя бы с одним фродом", f"{n_fraud_m:,} ({n_fraud_m / n_m:.1%})")
    add("максимум фродов у одного мерчанта", f"{int(f_all.max())} ({f_all.max() / F:.2%} всего фрода)")
    big = n_all >= MERCHANT_MIN_N
    add(f"мерчантов с объёмом не менее {MERCHANT_MIN_N} транзакций",
        f"{int(big.sum()):,} ({big.mean():.1%} мерчантов, {n_all[big].sum() / n_tx:.1%} транзакций, "
        f"{f_all[big].sum() / F:.1%} фрода)")

    # Мерчант с несколькими MCC: как часто встречается и какой MCC основной.
    n_by_mcc = np.bincount(c, minlength=n_c)
    pairs_df = pd.DataFrame({
        "m": pair_m, "c": pair_c,
        "k": np.bincount(pair_inv, minlength=n_pairs),
        "f": np.bincount(pair_inv, weights=y, minlength=n_pairs),
    }).sort_values("k", ascending=False)
    n_mcc_per_m = pairs_df.groupby("m").size()
    dom = pairs_df.drop_duplicates("m").set_index("m")          # основной MCC мерчанта
    dominant_c = dom["c"]
    dom_single = pd.Series(dom["k"].to_numpy() == n_by_mcc[dom["c"].to_numpy()], index=dom.index)
    add("мерчантов, у которых встречается более одного MCC", f"{int((n_mcc_per_m > 1).sum()):,}")
    single = pairs_df["k"].to_numpy() == n_by_mcc[pairs_df["c"].to_numpy()]
    add("MCC, в которых в данных представлен единственный мерчант",
        f"{int(single.sum())} из {n_c}; на них {pairs_df.loc[single, 'f'].sum() / F:.1%} фрода и "
        f"{pairs_df.loc[single, 'k'].sum() / n_tx:.1%} транзакций",
        "для таких мерчантов риск MCC и риск мерчанта не разделяются")
    mcc_desc = (df[["mcc", "mcc_description"]].drop_duplicates().drop_duplicates("mcc")
                .set_index("mcc")["mcc_description"].to_dict())

    # --- 1-2. Концентрация и сравнение с нулевой моделью ---
    order = rank_by_fraud(n_all, f_all)
    cum_f = np.cumsum(f_all[order]) / F
    cum_n = np.cumsum(n_all[order]) / n_tx

    probs = exp_all / exp_all.sum()
    grid = np.unique(np.round(np.logspace(0, np.log10(n_m), 80)).astype(int))
    top_k_list = [min(k, n_m) for k in MERCHANT_TOP_K]
    top_pct_list = [max(1, int(round(n_m * p / 100))) for p in MERCHANT_TOP_PCT]
    edges = np.array(MERCHANT_FRAUD_BINS, dtype=float)

    sim_topk, sim_toppct, sim_nfraud, sim_maxf, sim_bins, sim_curve = [], [], [], [], [], []
    for _ in range(MERCHANT_SIM_RUNS):
        cnt = rng.multinomial(F, probs)
        cs = np.sort(cnt)[::-1]
        cum = np.cumsum(cs) / F
        sim_topk.append([cum[k - 1] for k in top_k_list])
        sim_toppct.append([cum[k - 1] for k in top_pct_list])
        sim_nfraud.append(int((cnt > 0).sum()))
        sim_maxf.append(int(cs[0]))
        sim_bins.append(np.histogram(cnt[cnt > 0], bins=edges)[0])
        sim_curve.append(cum[grid - 1])
    sim_topk, sim_toppct = np.array(sim_topk), np.array(sim_toppct)
    sim_nfraud, sim_maxf = np.array(sim_nfraud), np.array(sim_maxf)
    sim_bins, sim_curve = np.array(sim_bins), np.array(sim_curve)

    def q(a, p):
        return np.percentile(a, p, axis=0)

    conc_rows = []

    def conc(metric, real, sim, tx_share=None, fmt="{:.1%}"):
        lo, mean, hi = q(sim, 2.5), np.mean(sim, axis=0), q(sim, 97.5)
        conc_rows.append({"metric": metric, "real": real, "null_mean": mean, "null_p2.5": lo,
                          "null_p97.5": hi, "tx_share_same_merchants": tx_share})
        extra = f", доля их транзакций {tx_share:.1%}" if tx_share is not None else ""
        print(f"  {metric}: {fmt.format(real)}  | при риске только по MCC: {fmt.format(mean)} "
              f"[{fmt.format(lo)}; {fmt.format(hi)}]{extra}")

    print("\n  Концентрация фрода на мерчантах (реальные данные и «нулевая» модель, где риск задаётся только MCC):")
    for i, k in enumerate(top_k_list):
        conc(f"доля фрода у топ-{k} мерчантов", cum_f[k - 1], sim_topk[:, i], cum_n[k - 1])
    for i, (p, k) in enumerate(zip(MERCHANT_TOP_PCT, top_pct_list)):
        conc(f"доля фрода у топ-{p}% мерчантов ({k})", cum_f[k - 1], sim_toppct[:, i], cum_n[k - 1])
    conc("мерчантов хотя бы с одним фродом", n_fraud_m, sim_nfraud, fmt="{:,.0f}")
    conc("максимум фродов у одного мерчанта", int(f_all.max()), sim_maxf, fmt="{:,.0f}")
    pd.DataFrame(conc_rows).to_csv(OUTPUT_DIR / "merchant_fraud_concentration.csv", index=False)

    # --- Распределение числа фродов на мерчанта ---
    real_bins = np.histogram(f_all[f_all > 0], bins=edges)[0]
    bin_idx = np.digitize(f_all, edges) - 1
    fraud_share_bin = np.bincount(bin_idx[f_all > 0], weights=f_all[f_all > 0], minlength=len(real_bins)) / F
    dist = pd.DataFrame({
        "fraud_per_merchant": MERCHANT_FRAUD_BIN_LABELS,
        "merchants_real": real_bins,
        "merchants_null_mean": sim_bins.mean(axis=0),
        "merchants_null_p2.5": q(sim_bins, 2.5),
        "merchants_null_p97.5": q(sim_bins, 97.5),
        "share_of_all_fraud_real": fraud_share_bin,
    })
    dist.to_csv(OUTPUT_DIR / "merchant_fraud_count_distribution.csv", index=False)
    print("\n  Число мерчантов по количеству фродов (реально / при риске только по MCC, среднее):")
    for _, r in dist.iterrows():
        print(f"    {r['fraud_per_merchant']:>7}: {int(r['merchants_real']):>7,} / {r['merchants_null_mean']:>9,.1f}"
              f"   (доля всего фрода: {r['share_of_all_fraud_real']:.1%})")

    # --- 3. Устойчивость во времени ---
    y_min, y_max = int(year.min()), int(year.max())
    split = _period_split_year(y_min, y_max)
    period_mask = {"A": year < split, "B": year >= split}
    period_name = {"A": f"{y_min}–{split - 1}", "B": f"{split}–{y_max}"}
    stab = []
    print(f"\n  Устойчивость: список формируется по одному периоду, оценивается на другом "
          f"({period_name['A']} и {period_name['B']}).")
    for src, dst in (("A", "B"), ("B", "A")):
        n_s, f_s = per_merchant(period_mask[src])
        n_d, f_d = per_merchant(period_mask[dst])
        exp_d = expected_by_mcc(period_mask[dst])
        tx_d, fr_d = float(n_d.sum()), float(f_d.sum())
        overall_d = fr_d / tx_d
        n_pos = int((f_s > 0).sum())               # мерчантов с фродом в периоде-источнике
        # Список «по числу фродов» не может быть длиннее числа мерчантов с фродом в
        # источнике: иначе он добивался бы мерчантами без фрода (произвольными).
        ks = sorted({min(k, n_pos) for k in top_k_list} | {n_pos})
        lists = {
            "по числу фродов": rank_by_fraud(n_s, f_s),
            "контроль: по объёму транзакций": np.argsort(-n_s, kind="stable"),
        }
        direction = f"{period_name[src]} → {period_name[dst]}"
        for list_name, ord_ in lists.items():
            for k in ks:
                sel = ord_[:k]
                n_sel, f_sel, e_sel = int(n_d[sel].sum()), float(f_d[sel].sum()), float(exp_d[sel].sum())
                rate = f_sel / n_sel if n_sel > 0 else np.nan
                stab.append({
                    "direction": direction, "list": list_name, "K": k,
                    "all_with_fraud_in_source": k == n_pos,
                    "merchants_with_fraud_in_source": int((f_s[sel] > 0).sum()),
                    "active_in_target": int((n_d[sel] > 0).sum()),
                    "tx_target": n_sel, "tx_share_target": n_sel / tx_d,
                    "fraud_target": int(f_sel), "fraud_share_target": f_sel / fr_d,
                    "fraud_rate_target": rate, "overall_rate_target": overall_d,
                    "lift_vs_overall": rate / overall_d if n_sel > 0 else np.nan,
                    "expected_fraud_by_mcc": e_sel,
                    "obs_to_exp_mcc": f_sel / e_sel if e_sel > 0 else np.nan,
                })
    stab = pd.DataFrame(stab)
    stab.to_csv(OUTPUT_DIR / "merchant_risk_stability.csv", index=False)
    for _, r in stab.iterrows():
        tag = " (все с фродом в источнике)" if r["all_with_fraud_in_source"] else ""
        print(f"    {r['direction']}, {r['list']}, K={r['K']}{tag}: активных {r['active_in_target']}, "
              f"доля транзакций {r['tx_share_target']:.1%}, доля фрода {r['fraud_share_target']:.1%}, "
              f"rate {r['fraud_rate_target']:.3%}, lift {r['lift_vs_overall']:.2f}, "
              f"факт/ожидание по остальным мерчантам MCC {r['obs_to_exp_mcc']:.2f}")

    # --- 4. Мерчанты с наибольшим fraud rate ---
    rate_all = f_all / np.maximum(n_all, 1)
    cand = np.flatnonzero(big)
    top_idx = cand[np.lexsort((-f_all[cand], -rate_all[cand]))][:MERCHANT_TOP_LIST]
    with np.errstate(invalid="ignore", divide="ignore"):
        lo, hi = wilson_ci(f_all[top_idx], n_all[top_idx])
    top = pd.DataFrame({
        "merchant_id": m_ids[top_idx],
        "mcc": [c_ids[dominant_c[i]] for i in top_idx],
        "mcc_description": [mcc_desc.get(c_ids[dominant_c[i]], "Unknown") for i in top_idx],
        "n": n_all[top_idx], "fraud": f_all[top_idx].astype(int),
        "fraud_rate": rate_all[top_idx], "ci_low": np.clip(lo, 0, None), "ci_high": hi,
        "single_merchant_mcc": [bool(dom_single[i]) for i in top_idx],
        "expected_fraud_by_mcc": exp_all[top_idx],
        "obs_to_exp_mcc": f_all[top_idx] / np.maximum(exp_all[top_idx], 1e-12),
    })
    top.to_csv(OUTPUT_DIR / "merchant_top_risky.csv", index=False)
    pd.DataFrame(summary).to_csv(OUTPUT_DIR / "merchant_summary.csv", index=False)

    # --- График ---
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    ax = axes[0, 0]
    ax.plot(grid, np.take(cum_f, grid - 1) * 100, color=PALETTE["fraud"], label="доля фрода")
    ax.plot(grid, np.take(cum_n, grid - 1) * 100, color=PALETTE["legitimate"], label="доля транзакций тех же мерчантов")
    ax.plot(grid, sim_curve.mean(axis=0) * 100, color="gray", linestyle="--",
            label="доля фрода при риске только по MCC")
    ax.set_xscale("log")
    ax.set_xlabel("Число мерчантов (упорядочены по числу фродов)")
    ax.set_ylabel("Накопленная доля, %")
    ax.set_title("Концентрация фрода на мерчантах")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    xb = np.arange(len(dist))
    w = 0.38
    ax.bar(xb - w / 2, dist["merchants_real"], w, color=PALETTE["fraud"], label="реальные данные")
    ax.bar(xb + w / 2, dist["merchants_null_mean"], w, color="#8C8C8C", label="риск только по MCC (среднее)")
    ax.set_yscale("log")
    ax.set_xticks(xb)
    ax.set_xticklabels(dist["fraud_per_merchant"])
    ax.set_xlabel("Число фродов у мерчанта")
    ax.set_ylabel("Число мерчантов (лог. шкала)")
    ax.set_title("Сколько мерчантов имеют столько фродов")
    ax.legend(frameon=False, loc="upper left")
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)

    ax = axes[1, 0]
    d = stab[stab["direction"] == f"{period_name['A']} → {period_name['B']}"]
    d_f = d[d["list"] == "по числу фродов"].set_index("K")
    d_c = d[d["list"] != "по числу фродов"].set_index("K")
    ks_plot = list(d_f.index)
    xs = np.arange(len(ks_plot))
    w = 0.27
    series = [
        ("lift к общему fraud rate, список по числу фродов", d_f["lift_vs_overall"], PALETTE["fraud"]),
        ("факт/ожидание по остальным мерчантам MCC, список по числу фродов", d_f["obs_to_exp_mcc"], "#8172B3"),
        ("lift, контроль: самые крупные по объёму", d_c["lift_vs_overall"], PALETTE["legitimate"]),
    ]
    ymax = 1.0
    for j, (lab, ser, color) in enumerate(series):
        vals = ser.reindex(ks_plot).fillna(0).to_numpy()
        ymax = max(ymax, float(vals.max()))
        ax.bar(xs + (j - 1) * w, vals, w, color=color, label=lab)
    ax.set_ylim(0, ymax * 1.4)
    ax.axhline(1, color="black", linestyle="--", linewidth=1)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"все с фродом ({k})" if bool(d_f.loc[k, "all_with_fraud_in_source"]) else f"топ-{k}"
                        for k in ks_plot])
    ax.set_ylabel("Кратность (1 = без отличия)")
    ax.set_title(f"Устойчивость: список по {period_name['A']}, оценка на {period_name['B']}")
    ax.legend(frameon=False, fontsize=8)
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)

    ax = axes[1, 1]
    show = top.head(15).iloc[::-1]
    labels = [f"{mid} · {str(desc)[:32]} · {fr}/{nn:,}"
              for mid, desc, fr, nn in zip(show["merchant_id"], show["mcc_description"], show["fraud"], show["n"])]
    ax.barh(np.arange(len(show)), show["fraud_rate"] * 100, color=PALETTE["fraud"])
    ax.set_yticks(np.arange(len(show)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.axvline(F / n_tx * 100, color="black", linestyle="--", linewidth=1, label="общий fraud rate")
    ax.set_xlabel("Fraud rate, %")
    ax.set_title(f"Топ-15 мерчантов по fraud rate (объём не менее {MERCHANT_MIN_N};\n"
                 f"подпись: id · MCC · фродов/транзакций)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.xaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)

    fig.suptitle("Мерчанты (merchant_id) и фрод", fontsize=13)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "merchants_vs_fraud.png")
    plt.close()

    print("  Сохранено: merchants_vs_fraud.png, merchant_summary.csv, merchant_fraud_concentration.csv, "
          "merchant_fraud_count_distribution.csv, merchant_risk_stability.csv, merchant_top_risky.csv")


# =============================================================================
# 21. ТАБЛИЦА ПО КЛИЕНТАМ: ФРОД И КРЕДИТНЫЙ РЕЙТИНГ
# =============================================================================

def clients_fraud_table(df: pd.DataFrame) -> None:
    """
    Сохраняет в csv по одной строке на клиента (только клиенты, у которых есть
    размеченные транзакции): число фродов и транзакций за всё время, доля фрода и
    кредитный рейтинг. Анализ не выполняется, только выгрузка данных.
    """
    print("\n[STEP 21] Таблица по клиентам: фрод и кредитный рейтинг...")

    table = (
        df.groupby("client_id")
        .agg(fraud_count=("is_fraud", "sum"),
             tx_count=("is_fraud", "size"),
             credit_score=("user_credit_score", "first"))
        .reset_index()
    )
    table["fraud_share"] = table["fraud_count"] / table["tx_count"]
    table = table[["client_id", "fraud_count", "tx_count", "fraud_share", "credit_score"]]
    table.to_csv(OUTPUT_DIR / "clients_fraud_credit_score.csv", index=False)

    print(f"  Клиентов: {len(table):,}; фродов: {int(table['fraud_count'].sum()):,}; "
          f"транзакций: {int(table['tx_count'].sum()):,}")
    print("  Сохранено: clients_fraud_credit_score.csv "
          "(client_id, fraud_count, tx_count, fraud_share, credit_score)")


# =============================================================================
# 22. ВРЕМЕННОЙ ПРОФИЛЬ ФРОДА У МЕРЧАНТОВ
# =============================================================================

# Профиль строится для мерчантов, у которых не менее стольких фродов: при меньшем
# числе случаев «профиль во времени» из нескольких точек ничего не говорит.
PROFILE_MIN_FRAUD = 10
# Сколько мерчантов показывать на графике в каждой из двух групп.
PROFILE_TOP = 30
# Классификация по доле фрода в трёх самых «фродовых» месяцах мерчанта:
# не менее PROFILE_BURST_SHARE - всплеск, менее PROFILE_PERSISTENT_SHARE - постоянный
# фон, между ними - смешанный. Пороги условные, это эвристика для описания, а не тест.
PROFILE_BURST_SHARE = 0.8
PROFILE_PERSISTENT_SHARE = 0.5
PROFILE_CLASSES = ["всплеск", "смешанный", "постоянный"]


def _month_label(idx: int) -> str:
    """Номер месяца (год * 12 + месяц - 1) -> 'ГГГГ-ММ'."""
    return f"{int(idx) // 12}-{int(idx) % 12 + 1:02d}"


def merchant_time_profile(df: pd.DataFrame) -> None:
    """
    Дополняет STEP 20: постоянен ли риск мерчанта во времени или это всплеск.

    Рассматриваются мерчанты с не менее чем PROFILE_MIN_FRAUD фродами. Для каждого:
      - первый и последний месяц с фродом, число месяцев с фродом, число месяцев с
        транзакциями;
      - пиковый месяц и доля фрода мерчанта в нём и в трёх самых «фродовых» месяцах;
      - число фродов в двух календарных периодах (граница - середина диапазона лет
        области анализа, см. _period_split_year);
      - класс профиля: всплеск / смешанный / постоянный (пороги PROFILE_*).
    Две группы для графика: топ мерчантов по числу фродов и «аномальные» мерчанты
    (наибольшее отношение факта к ожиданию по остальным мерчантам того же MCC; MCC
    с единственным мерчантом исключены, так как для них ожидание не определено).
    """
    print("\n[STEP 22] Временной профиль фрода у мерчантов...")

    if "merchant_id" not in df.columns:
        print("  [WARN] нет столбца merchant_id — шаг пропущен")
        return

    ok = df["merchant_id"].notna().to_numpy()
    m, m_ids = pd.factorize(df["merchant_id"].to_numpy()[ok])
    c, c_ids = pd.factorize(df["mcc"].to_numpy()[ok])
    y = df["is_fraud"].to_numpy()[ok].astype(np.int64)
    n_m, n_c = len(m_ids), len(c_ids)
    n_all = np.bincount(m, minlength=n_m).astype(float)
    f_all = np.bincount(m, weights=y, minlength=n_m)
    total_rate = f_all.sum() / n_all.sum()

    # --- Ожидание по остальным мерчантам MCC (как в STEP 20) ---
    pair_uniq, pair_inv = np.unique(m.astype(np.int64) * n_c + c, return_inverse=True)
    pair_m, pair_c = pair_uniq // n_c, pair_uniq % n_c
    n_pair = np.bincount(pair_inv, minlength=len(pair_uniq)).astype(float)
    f_pair = np.bincount(pair_inv, weights=y, minlength=len(pair_uniq))
    n_mcc = np.bincount(pair_c, weights=n_pair, minlength=n_c)
    f_mcc = np.bincount(pair_c, weights=f_pair, minlength=n_c)
    n_rest = n_mcc[pair_c] - n_pair
    p = np.where(n_rest > 0, (f_mcc[pair_c] - f_pair) / np.maximum(n_rest, 1), total_rate)
    expected = np.bincount(pair_m, weights=n_pair * p, minlength=n_m)

    pairs_df = pd.DataFrame({"m": pair_m, "c": pair_c, "k": n_pair}).sort_values("k", ascending=False)
    dominant_c = pairs_df.drop_duplicates("m").set_index("m")["c"].reindex(np.arange(n_m)).to_numpy()
    single = np.bincount(pair_c, minlength=n_c)[dominant_c] == 1     # единственный мерчант в своём MCC
    mcc_desc = (df[["mcc", "mcc_description"]].drop_duplicates().drop_duplicates("mcc")
                .set_index("mcc")["mcc_description"].to_dict())

    # --- Какие мерчанты рассматриваем ---
    eligible = f_all >= PROFILE_MIN_FRAUD
    el = np.flatnonzero(eligible)
    if len(el) == 0:
        print(f"  [WARN] нет мерчантов с {PROFILE_MIN_FRAUD} и более фродами — шаг пропущен")
        return
    ratio = np.where(expected > 0, f_all / np.maximum(expected, 1e-12), 0.0)
    top_idx = el[np.argsort(-f_all[el], kind="stable")][:PROFILE_TOP]
    cand = el[~single[el]]
    anom_idx = cand[np.argsort(-ratio[cand], kind="stable")][:PROFILE_TOP]
    print(f"  Мерчантов с {PROFILE_MIN_FRAUD} и более фродами: {len(el):,} "
          f"({f_all[el].sum() / f_all.sum():.1%} всего фрода)")

    # --- Помесячные ряды для этих мерчантов ---
    row_mask = eligible[m]
    dts = pd.DatetimeIndex(df["date"].to_numpy()[ok][row_mask])
    month_arr = dts.year.to_numpy() * 12 + dts.month.to_numpy() - 1
    mon = pd.DataFrame({"m": m[row_mask], "month": month_arr, "fraud": y[row_mask]})
    monthly = mon.groupby(["m", "month"], as_index=False).agg(tx=("fraud", "size"), fraud=("fraud", "sum"))

    split_year = _period_split_year(df["date"].min().year, df["date"].max().year)
    split_month = split_year * 12
    g = monthly.groupby("m")
    prof = pd.DataFrame({
        "active_months": g.size(),
        "first_tx_month": g["month"].min(),
        "last_tx_month": g["month"].max(),
    })
    fm = monthly[monthly["fraud"] > 0]
    gf = fm.groupby("m")
    prof["months_with_fraud"] = gf.size()
    prof["first_fraud_month"] = gf["month"].min()
    prof["last_fraud_month"] = gf["month"].max()
    prof["peak_month"] = fm.loc[gf["fraud"].idxmax()].set_index("m")["month"]
    prof["peak_month_fraud"] = gf["fraud"].max()
    prof["top3_months_fraud"] = (fm.sort_values(["m", "fraud"], ascending=[True, False])
                                 .groupby("m").head(3).groupby("m")["fraud"].sum())
    prof["fraud_before_split"] = fm[fm["month"] < split_month].groupby("m")["fraud"].sum()
    prof["fraud_after_split"] = fm[fm["month"] >= split_month].groupby("m")["fraud"].sum()
    prof = prof.reindex(el)
    prof[["fraud_before_split", "fraud_after_split"]] = prof[["fraud_before_split", "fraud_after_split"]].fillna(0)

    prof["fraud_span_months"] = prof["last_fraud_month"] - prof["first_fraud_month"] + 1
    prof["fraud"] = f_all[el].astype(int)
    prof["tx"] = n_all[el].astype(int)
    prof["fraud_rate"] = f_all[el] / n_all[el]
    prof["expected_fraud_by_mcc"] = expected[el]
    prof["obs_to_exp_mcc"] = ratio[el]
    prof["single_merchant_mcc"] = single[el]
    prof["peak_month_share"] = prof["peak_month_fraud"] / prof["fraud"]
    prof["top3_months_share"] = prof["top3_months_fraud"] / prof["fraud"]
    prof["profile"] = np.select(
        [prof["top3_months_share"] >= PROFILE_BURST_SHARE, prof["top3_months_share"] < PROFILE_PERSISTENT_SHARE],
        ["всплеск", "постоянный"], default="смешанный")
    prof["fraud_in_both_periods"] = (prof["fraud_before_split"] > 0) & (prof["fraud_after_split"] > 0)
    prof["in_top_by_fraud"] = np.isin(el, top_idx)
    prof["in_top_anomalous"] = np.isin(el, anom_idx)

    out = prof.reset_index().rename(columns={"index": "m"})
    out["merchant_id"] = m_ids[out["m"].to_numpy()]
    dom_c = dominant_c[out["m"].to_numpy()]
    out["mcc"] = [c_ids[i] for i in dom_c]
    out["mcc_description"] = [mcc_desc.get(c_ids[i], "Unknown") for i in dom_c]
    for col in ["first_tx_month", "last_tx_month", "first_fraud_month", "last_fraud_month", "peak_month"]:
        out[col] = out[col].map(_month_label)
    out = out.sort_values("fraud", ascending=False)
    cols = ["merchant_id", "mcc", "mcc_description", "single_merchant_mcc", "tx", "fraud", "fraud_rate",
            "expected_fraud_by_mcc", "obs_to_exp_mcc", "profile", "active_months", "months_with_fraud",
            "first_tx_month", "last_tx_month", "first_fraud_month", "last_fraud_month", "fraud_span_months",
            "peak_month", "peak_month_fraud", "peak_month_share", "top3_months_share",
            "fraud_before_split", "fraud_after_split", "fraud_in_both_periods",
            "in_top_by_fraud", "in_top_anomalous"]
    out[cols].to_csv(OUTPUT_DIR / "merchant_time_profile.csv", index=False)

    # --- Сводка по классам профиля ---
    scopes = [
        (f"все мерчанты с {PROFILE_MIN_FRAUD} и более фродами", prof),
        (f"топ-{PROFILE_TOP} по числу фродов", prof[prof["in_top_by_fraud"]]),
        (f"топ-{PROFILE_TOP} аномальных (факт/ожидание по MCC)", prof[prof["in_top_anomalous"]]),
    ]
    rows = []
    print(f"\n  Профиль (всплеск: ≥{PROFILE_BURST_SHARE:.0%} фрода в трёх месяцах; "
          f"постоянный: <{PROFILE_PERSISTENT_SHARE:.0%}):")
    for scope, sub in scopes:
        for cls in PROFILE_CLASSES:
            s = sub[sub["profile"] == cls]
            rows.append({
                "scope": scope, "profile": cls, "merchants": len(s),
                "share_of_merchants": len(s) / len(sub) if len(sub) else np.nan,
                "fraud": int(s["fraud"].sum()),
                "share_of_fraud": s["fraud"].sum() / sub["fraud"].sum() if len(sub) else np.nan,
                "median_months_with_fraud": s["months_with_fraud"].median() if len(s) else np.nan,
                "median_peak_month_share": s["peak_month_share"].median() if len(s) else np.nan,
                "share_fraud_in_both_periods": s["fraud_in_both_periods"].mean() if len(s) else np.nan,
            })
            r = rows[-1]
            print(f"    {scope} | {cls}: мерчантов {r['merchants']} ({r['share_of_merchants']:.0%}), "
                  f"доля фрода {r['share_of_fraud']:.0%}, медиана месяцев с фродом {r['median_months_with_fraud']}, "
                  f"медианная доля пика {r['median_peak_month_share']:.0%}")
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "merchant_time_profile_summary.csv", index=False)
    print(f"  Мерчантов с фродом в обоих периодах: {prof['fraud_in_both_periods'].mean():.0%} "
          f"(граница периодов — {split_year} год)")

    # --- Помесячные данные выбранных мерчантов (для проверки и графиков) ---
    sel_codes = list(dict.fromkeys(list(top_idx) + list(anom_idx)))
    long_df = monthly[monthly["m"].isin(sel_codes)].copy()
    long_df["merchant_id"] = m_ids[long_df["m"].to_numpy()]
    long_df["month"] = long_df["month"].map(_month_label)
    long_df[["merchant_id", "month", "tx", "fraud"]].to_csv(OUTPUT_DIR / "merchant_monthly_fraud.csv", index=False)

    # --- График ---
    month_min, month_max = int(monthly["month"].min()), int(monthly["month"].max())
    months = np.arange(month_min, month_max + 1)
    piv = monthly.pivot(index="m", columns="month", values="fraud")
    first_year = month_min // 12 + (1 if month_min % 12 else 0)      # первый январь внутри ряда
    year_ticks = [yr * 12 - month_min for yr in range(first_year, month_max // 12 + 1)]
    year_labels = [str(yr) for yr in range(first_year, month_max // 12 + 1)]
    cmap = plt.get_cmap("Oranges").copy()
    cmap.set_bad("#E6E6E6")          # серый: у мерчанта в этом месяце нет транзакций

    fig = plt.figure(figsize=(16, 19))
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 0.55], hspace=0.28)

    for k, (idx, title) in enumerate([
        (top_idx, f"Топ-{PROFILE_TOP} мерчантов по числу фродов"),
        (anom_idx, f"Топ-{PROFILE_TOP} аномальных мерчантов (наибольшее отношение факта к ожиданию по MCC)"),
    ]):
        ax = fig.add_subplot(gs[k])
        heat = piv.reindex(index=idx, columns=months).to_numpy(dtype=float)
        vmax = max(1.0, float(np.nanmax(heat)))
        im = ax.imshow(np.ma.masked_invalid(heat), aspect="auto", cmap=cmap,
                       norm=mcolors.PowerNorm(0.5, vmin=0, vmax=vmax), interpolation="nearest")
        ax.set_yticks(np.arange(len(idx)))
        ax.set_yticklabels([f"{m_ids[i]} · {str(mcc_desc.get(c_ids[dominant_c[i]], ''))[:22]} · "
                            f"{int(f_all[i])}/{int(n_all[i]):,}" for i in idx], fontsize=7)
        ax.set_xticks(year_ticks)
        ax.set_xticklabels(year_labels)
        ax.set_title(title + "\n(подпись: id · MCC · фродов/транзакций; серый — нет транзакций)", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01, label="фродов в месяц")

    ax = fig.add_subplot(gs[2])
    summ = pd.DataFrame(rows)
    allm = summ[summ["scope"] == scopes[0][0]].set_index("profile").reindex(PROFILE_CLASSES)
    xb = np.arange(len(PROFILE_CLASSES))
    w = 0.38
    ax.bar(xb - w / 2, allm["share_of_merchants"] * 100, w, color=PALETTE["legitimate"], label="доля мерчантов")
    ax.bar(xb + w / 2, allm["share_of_fraud"] * 100, w, color=PALETTE["fraud"], label="доля фрода")
    ax.set_xticks(xb)
    ax.set_xticklabels(PROFILE_CLASSES)
    ax.set_ylabel("%")
    ax.set_title(f"Профили мерчантов с {PROFILE_MIN_FRAUD} и более фродами (всплеск — ≥{PROFILE_BURST_SHARE:.0%} "
                 f"фрода в трёх месяцах)")
    ax.legend(frameon=False)
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)

    fig.suptitle("Временной профиль фрода у мерчантов", fontsize=13, y=0.92)
    plt.savefig(OUTPUT_DIR / "merchant_time_profile.png", bbox_inches="tight")
    plt.close()

    print("  Сохранено: merchant_time_profile.png, merchant_time_profile.csv, "
          "merchant_time_profile_summary.csv, merchant_monthly_fraud.csv")


# =============================================================================
# 23. РАЗДЕЛЕНИЕ TRAIN / TEST И НОВЫЕ ЗНАЧЕНИЯ В ТЕСТЕ
# =============================================================================

# Столбцы-сущности, для которых проверяется, встречалось ли значение раньше.
NOVELTY_COLUMNS = ["client_id", "card_id", "merchant_id", "mcc", "merchant_city", "merchant_state", "zip"]


def _novelty_row(sample: pd.Series, reference: pd.Series) -> dict:
    """
    Доля транзакций и уникальных значений выборки, которых нет в опорной выборке.
    Пропуски не учитываются (например, у онлайн-транзакций нет штата и индекса).
    Метка фрода не используется.
    """
    s = sample.dropna()
    ref_values = pd.Index(pd.unique(reference.dropna()))
    uniq = pd.Index(pd.unique(s))
    return {
        "n_tx": int(len(s)),
        "tx_unseen_share": float((~s.isin(ref_values)).mean()) if len(s) else np.nan,
        "n_entities": int(len(uniq)),
        "entities_unseen_share": float((~uniq.isin(ref_values)).mean()) if len(uniq) else np.nan,
    }


def split_description(df: pd.DataFrame) -> None:
    """
    Описание временного разделения и характеристики «новизны» значений.

    1. split_summary.csv: размеры train и test (период, число транзакций, фрода,
       доля, уровень фрода, число клиентов, карт, мерчантов, MCC).
    2. entity_novelty.csv: какая доля транзакций и уникальных значений
       (клиент, карта, мерчант, MCC, город, штат, индекс) ранее не встречалась:
         - для каждого года train относительно предыдущих лет train;
         - для последних месяцев train (столько же месяцев, сколько в тесте)
           относительно остального train: внутренний аналог теста;
         - для test относительно train.
       Для решений о признаках используется внутренний аналог из train; значения
       test показывают лишь, насколько тест «новый». Метки фрода здесь не нужны.
    """
    print("\n[STEP 23] Разделение train/test и новые значения в тесте...")

    dates = df["date"].to_numpy()
    if not df["date"].is_monotonic_increasing:
        raise ValueError("Ожидается, что df отсортирован по дате (см. load_and_merge).")
    k = int(np.searchsorted(dates, TEST_START_DATE.to_datetime64(), side="left"))
    if k == 0 or k == len(df):
        print("  [WARN] граница train/test не делит данные — шаг пропущен")
        return

    ent_cols = [c for c in NOVELTY_COLUMNS if c in df.columns]
    d = df[["date", "is_fraud"] + ent_cols]
    train, test = d.iloc[:k], d.iloc[k:]
    total_fraud = int(d["is_fraud"].sum())

    # --- 1. Размеры выборок ---
    rows = []
    for name, part in (("train", train), ("test", test), ("всего", d)):
        n, f = len(part), int(part["is_fraud"].sum())
        t0, t1 = part["date"].min(), part["date"].max()
        rows.append({
            "sample": name, "date_from": t0.date(), "date_to": t1.date(),
            "months": (t1.year - t0.year) * 12 + t1.month - t0.month + 1,
            "transactions": n, "share_of_transactions": n / len(d),
            "fraud": f, "share_of_fraud": f / total_fraud, "fraud_rate": f / n,
            "legit_to_fraud_ratio": (n - f) / f if f else np.nan,
            **{f"unique_{c}": int(part[c].nunique()) for c in ("client_id", "card_id", "merchant_id", "mcc")
               if c in part.columns},
        })
    summ = pd.DataFrame(rows)
    summ.to_csv(OUTPUT_DIR / "split_summary.csv", index=False)
    print(summ.drop(columns=["share_of_transactions", "share_of_fraud", "fraud_rate"]).to_string(index=False))
    for r in rows:
        print(f"  {r['sample']}: {r['transactions']:,} транзакций ({r['share_of_transactions']:.1%}), "
              f"фрода {r['fraud']:,} ({r['share_of_fraud']:.1%}), уровень фрода {r['fraud_rate']:.4%}, "
              f"легальных на один фрод: {r['legit_to_fraud_ratio']:.0f}")

    # --- 2. Новизна значений ---
    years = d["date"].dt.year.to_numpy()
    train_dates, train_years = dates[:k], years[:k]
    out = []

    def add(label, kind, ref, sample):
        for col in ent_cols:
            r = _novelty_row(sample[col], ref[col])
            r.update({"sample": label, "kind": kind, "entity": col})
            out.append(r)

    ys = np.unique(train_years)
    for yr in ys[1:]:
        a = int(np.searchsorted(train_years, yr, side="left"))
        b = int(np.searchsorted(train_years, yr + 1, side="left"))
        ref_label = f"{ys[0]}" if yr - 1 == ys[0] else f"{ys[0]}–{yr - 1}"
        add(f"{yr} против {ref_label}", "год train к предыдущим годам", train.iloc[:a], train.iloc[a:b])

    t0, t1 = test["date"].min(), test["date"].max()
    test_months = (t1.year - t0.year) * 12 + t1.month - t0.month + 1
    cut = (TEST_START_DATE - pd.DateOffset(months=test_months)).to_datetime64()
    c = int(np.searchsorted(train_dates, cut, side="left"))
    if c > 0:
        add(f"train, последние {test_months} мес. против предыдущих", "внутренний аналог теста в train",
            train.iloc[:c], train.iloc[c:])
    add("test против train", "test к train", train, test)

    nov = pd.DataFrame(out)[["kind", "sample", "entity", "n_tx", "tx_unseen_share",
                             "n_entities", "entities_unseen_share"]]
    nov.to_csv(OUTPUT_DIR / "entity_novelty.csv", index=False)

    wide = nov.pivot(index="sample", columns="entity", values="tx_unseen_share")
    order = list(dict.fromkeys(nov["sample"]))
    print("\n  Доля транзакций со значением, которого не было в опорной выборке:")
    print((wide.reindex(index=order, columns=ent_cols) * 100).round(2).to_string())
    print("  Сохранено: split_summary.csv, entity_novelty.csv")


# =============================================================================
# 24. ИЗУЧЕНИЕ СТРУКТУРЫ ДАННЫХ: PCA, UMAP, t-SNE
# =============================================================================

DIMRED_SEED = 42
# Выборка для визуализации: все методы строятся по подвыборке (7 млн строк в t-SNE/UMAP
# не поместить). Фрод берётся с повышенной долей (1:9 вместо 1:695), иначе его не видно
# на графике; это только для визуализации, метрики качества считаются с поправкой на долю.
DIMRED_N_FRAUD = 5000
DIMRED_N_LEGIT = 45000
DIMRED_TSNE_N_FRAUD = 1500        # t-SNE существенно медленнее UMAP -> меньшая выборка
DIMRED_TSNE_N_LEGIT = 13500
DIMRED_UMAP_NEIGHBORS = 30
DIMRED_UMAP_MIN_DIST = 0.1
DIMRED_TSNE_PERPLEXITY = 50
DIMRED_KNN = 10                    # число соседей для оценки качества разделения
DIMRED_PCA_COMPONENTS = 30
DIMRED_TOP_CLIENTS = 8             # сколько клиентов подсвечивать на рисунках
DIMRED_ERROR_TYPES = ["Bad Card Number", "Bad CVV", "Bad Expiration", "Bad PIN",
                      "Bad Zipcode", "Insufficient Balance", "Technical Glitch"]
DIMRED_CATEGORICAL = ["use_chip", "user_gender", "card_card_brand", "card_card_type",
                      "card_has_chip", "mcc"]
# Блоки сильно коррелированных признаков для проверки идеи «объединить, а не исключать»
DIMRED_BLOCKS = {
    "доход (2 признака)": ["user_per_capita_income_num", "user_yearly_income_num"],
    "доход, долг, лимит карты (4 признака)": ["user_per_capita_income_num", "user_yearly_income_num",
                                              "user_total_debt_num", "card_credit_limit_num"],
}


def _dimred_features(s: pd.DataFrame):
    """
    Матрицы признаков для выборки s.
      numeric: 14 числовых признаков (как во входе моделей; вместо user_current_age -
               возраст на момент транзакции), стандартизованные.
      mixed:   numeric + 7 индикаторов errors + one-hot категориальных признаков
               (use_chip, пол, платёжная система, тип карты, наличие чипа, MCC) -
               близко к реальному входу моделей.
    """
    from sklearn.preprocessing import StandardScaler

    num = pd.DataFrame({
        "amount": s["amount_num"].to_numpy(),
        "age_at_transaction": _age_at_transaction(s).to_numpy(),
        "user_retirement_age": s["user_retirement_age"].to_numpy(),
        "user_latitude": s["user_latitude"].to_numpy(),
        "user_longitude": s["user_longitude"].to_numpy(),
        "user_yearly_income": s["user_yearly_income_num"].to_numpy(),
        "user_total_debt": s["user_total_debt_num"].to_numpy(),
        "user_credit_score": s["user_credit_score"].to_numpy(),
        "user_num_credit_cards": s["user_num_credit_cards"].to_numpy(),
        "card_num_cards_issued": s["card_num_cards_issued"].to_numpy(),
        "card_credit_limit": s["card_credit_limit_num"].to_numpy(),
        "card_year_pin_last_changed": s["card_year_pin_last_changed"].to_numpy(),
        "card_expires_year": _month_year_to_ts(s["card_expires"]).dt.year.to_numpy(),
        "card_acct_open_year": _month_year_to_ts(s["card_acct_open_date"]).dt.year.to_numpy(),
    }).astype(float)
    num = num.fillna(num.median())
    X_num = StandardScaler().fit_transform(num.to_numpy())

    err = s["errors"].fillna("").astype(str)
    err_df = pd.DataFrame({f"err_{t}": err.str.contains(t, regex=False).astype(np.float32).to_numpy()
                           for t in DIMRED_ERROR_TYPES})
    cat = pd.get_dummies(s[DIMRED_CATEGORICAL].astype(str).reset_index(drop=True),
                         prefix_sep="=", dtype=np.float32)
    names_num = list(num.columns)
    names_mixed = names_num + list(err_df.columns) + list(cat.columns)
    X_mixed = np.hstack([X_num, err_df.to_numpy(), cat.to_numpy()]).astype(np.float32)
    return X_num.astype(np.float32), X_mixed, names_num, names_mixed


def _knn_metrics(X: np.ndarray, y: np.ndarray, client: np.ndarray, k: int = DIMRED_KNN) -> dict:
    """
    Качество локальной структуры в пространстве X.
      fraud_enrichment: средняя доля фрода среди k ближайших соседей фродовой точки,
                        делённая на долю фрода в выборке. 1 - соседи как случайные,
                        больше 1 - фрод образует локальные группы.
      same_client:      средняя доля соседей, принадлежащих тому же клиенту, и ожидаемая
                        при случайном выборе (если много больше - структура определяется
                        клиентом, а не признаками фрода).
      Разложение для фродовых точек: доля фрода среди соседей того же клиента и среди
      соседей других клиентов, а также обогащение, ожидаемое, если бы фрод группировался
      только из-за различий клиентов по доле фрода (enrichment_expected_client_only).
      Если фактическое обогащение заметно выше ожидаемого, фрод группируется и по
      признакам операции, а не только по клиенту.
    """
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
    idx = nn.kneighbors(X, return_distance=False)[:, 1:]
    base = float(y.mean())
    share = y[idx].mean(axis=1)
    codes = pd.factorize(client)[0]
    p = np.bincount(codes) / len(codes)
    same = codes[idx] == codes[:, None]
    fr = y == 1
    # Разложение для фродовых точек: соседи того же клиента и других клиентов.
    nb = y[idx][fr]
    sm = same[fr]
    # Ожидание «только клиентский эффект»: сосед того же клиента фродовый с вероятностью,
    # равной доле фрода у этого клиента в выборке (без самой точки), сосед другого
    # клиента - с вероятностью, равной доле фрода в выборке.
    cs = np.bincount(codes, weights=y.astype(float))
    cn = np.bincount(codes).astype(float)
    p_client = np.where(cn[codes] > 1, (cs[codes] - y) / np.maximum(cn[codes] - 1, 1), base)
    expected = (same * p_client[:, None] + (~same) * base).mean(axis=1)
    return {
        "fraud_enrichment": float(share[fr].mean() / base) if base > 0 and fr.any() else np.nan,
        "same_client_share": float(same.mean()),
        "same_client_expected_random": float((p ** 2).sum()),
        "fraud_pts_same_client_nbr_share": float(sm.mean()) if fr.any() else np.nan,
        "fraud_share_among_same_client_nbrs": float(nb[sm].mean()) if sm.any() else np.nan,
        "fraud_share_among_other_client_nbrs": float(nb[~sm].mean()) if (~sm).any() else np.nan,
        "enrichment_expected_client_only": float(expected[fr].mean() / base) if fr.any() else np.nan,
        "legit_pts_fraud_share_among_nbrs": float(share[~fr].mean()),
    }


def _rank_biserial(x: np.ndarray, y: np.ndarray) -> float:
    """Ранговый бисериальный коэффициент 2*AUC - 1 между признаком x и меткой y (0/1)."""
    from scipy import stats
    u = stats.mannwhitneyu(x[y == 1], x[y == 0], alternative="two-sided", method="asymptotic")
    return float(2 * u.statistic / ((y == 1).sum() * (y == 0).sum()) - 1)


DIMRED_CLUSTER_MIN_SIZE = 20       # минимальный размер группы для HDBSCAN на карте UMAP


def _profile_embedding_clusters(pts: pd.DataFrame, method: str) -> None:
    """
    Выделяет плотные группы точек на двумерной карте (HDBSCAN) и описывает каждую:
    размер, доля фрода, число клиентов и доля самого частого клиента, доля онлайн-
    оплат, самая частая MCC-категория, доля операций с ошибкой.
    Сохраняет umap_clusters.csv (все группы) и umap_clusters_summary.csv (сводка).
    """
    try:
        from sklearn.cluster import HDBSCAN
    except ImportError:
        print("  [WARN] HDBSCAN недоступен (нужен scikit-learn >= 1.3) — профиль групп пропущен.")
        return
    rows, summ = [], []
    for vname, g in pts.groupby("view", sort=False):
        lab = HDBSCAN(min_cluster_size=DIMRED_CLUSTER_MIN_SIZE).fit_predict(g[["x", "y"]].to_numpy())
        g = g.assign(cluster=lab)
        base = g["is_fraud"].mean()
        for cl, h in g[g["cluster"] >= 0].groupby("cluster"):
            vc = h["client_id"].value_counts(normalize=True)
            mc = h["mcc"].value_counts(normalize=True)
            rows.append({"view": vname, "cluster": int(cl), "n": len(h), "fraud": int(h["is_fraud"].sum()),
                         "fraud_share": h["is_fraud"].mean(), "clients": h["client_id"].nunique(),
                         "top_client_share": vc.iloc[0],
                         "online_share": (h["use_chip"] == "Online Transaction").mean(),
                         "top_mcc": mc.index[0], "top_mcc_share": mc.iloc[0],
                         "error_share": h["has_error"].mean()})
        c = pd.DataFrame([r for r in rows if r["view"] == vname])
        tot_f = g["is_fraud"].sum()
        rec = {"view": vname, "clusters": len(c), "noise_share": float((lab < 0).mean()),
               "fraud_in_noise_share": float(g.loc[lab < 0, "is_fraud"].sum() / tot_f),
               "points_in_single_client_clusters": float(c.loc[c["top_client_share"] >= 0.9, "n"].sum() / len(g)),
               "single_client_clusters": int((c["top_client_share"] >= 0.9).sum())}
        for t in (0.3, 0.5):
            h = c[c["fraud_share"] >= t]
            rec[f"clusters_fraud_ge_{t}"] = len(h)
            rec[f"points_share_fraud_ge_{t}"] = float(h["n"].sum() / len(g))
            rec[f"fraud_captured_fraud_ge_{t}"] = float(h["fraud"].sum() / tot_f)
        summ.append(rec)
        print(f"  {method} [{vname}]: групп {rec['clusters']}, в группах одного клиента (≥90%) "
              f"{rec['points_in_single_client_clusters']:.0%} точек; групп с долей фрода ≥50%: "
              f"{rec['clusters_fraud_ge_0.5']} ({rec['fraud_captured_fraud_ge_0.5']:.1%} фрода выборки), "
              f"≥30%: {rec['clusters_fraud_ge_0.3']} ({rec['fraud_captured_fraud_ge_0.3']:.1%})")
    (pd.DataFrame(rows).sort_values(["view", "fraud"], ascending=[True, False])
       .to_csv(OUTPUT_DIR / "umap_clusters.csv", index=False))
    pd.DataFrame(summ).to_csv(OUTPUT_DIR / "umap_clusters_summary.csv", index=False)


def dimensionality_reduction(df: pd.DataFrame) -> None:
    """
    Структура данных методами PCA, UMAP и t-SNE (только область train).

    1. PCA на подвыборке: доля объяснённой дисперсии, нагрузки главных компонент,
       связь компонент с фродом, двумерная проекция.
    2. PCA отдельных блоков сильно коррелированных признаков (доход; доход, долг, лимит):
       сколько информации блока сохраняет одна главная компонента и сохраняется ли
       её связь с фродом (альтернатива исключению признака).
    3. UMAP и t-SNE: двумерные карты в двух представлениях признаков (числовые;
       числовые + errors + категориальные) с подсветкой класса, способа оплаты и клиентов.
       t-SNE используется только для анализа структуры; UMAP и PCA допускают применение
       обученного преобразования к новым данным.
    4. dimred_summary.csv: сравнение методов по доле фрода среди ближайших соседей
       и доле соседей того же клиента.

    Все преобразования обучаются только на выборке из train.
    """
    print("\n[STEP 24] PCA, UMAP, t-SNE...")
    try:
        from sklearn.decomposition import PCA
        from sklearn.manifold import TSNE
    except ImportError:
        print("  scikit-learn не установлен — шаг пропущен (pip install scikit-learn).")
        return
    try:
        import umap
    except ImportError:
        umap = None
        print("  [WARN] umap-learn не установлен — UMAP будет пропущен (pip install umap-learn).")
    import time

    rng = np.random.default_rng(DIMRED_SEED)
    y_all = df["is_fraud"].to_numpy().astype(int)
    pos_f, pos_l = np.flatnonzero(y_all == 1), np.flatnonzero(y_all == 0)

    def draw(n_f, n_l):
        f = rng.choice(pos_f, size=min(n_f, len(pos_f)), replace=False)
        l = rng.choice(pos_l, size=min(n_l, len(pos_l)), replace=False)
        return np.sort(np.concatenate([f, l]))

    cols = (["date", "is_fraud", "client_id", "use_chip", "errors", "mcc", "amount_num",
             "user_birth_year", "user_birth_month", "user_retirement_age", "user_latitude",
             "user_longitude", "user_yearly_income_num", "user_total_debt_num",
             "user_credit_score", "user_num_credit_cards", "card_num_cards_issued",
             "card_credit_limit_num", "card_year_pin_last_changed", "card_expires",
             "card_acct_open_date"] + [c for c in DIMRED_CATEGORICAL if c not in ("use_chip", "mcc")])
    cols = list(dict.fromkeys(cols))

    idx = draw(DIMRED_N_FRAUD, DIMRED_N_LEGIT)
    s = df[cols].iloc[idx].reset_index(drop=True)
    y = s["is_fraud"].to_numpy().astype(int)
    client = s["client_id"].to_numpy()
    chan = s["use_chip"].astype(str).to_numpy()
    print(f"  Выборка: {len(s):,} транзакций, из них фрода {int(y.sum()):,} ({y.mean():.1%}; "
          f"в train {df['is_fraud'].mean():.3%})")

    X_num, X_mix, names_num, names_mix = _dimred_features(s)
    views = {"числовые признаки": (X_num, names_num),
             "числовые + errors + категориальные": (X_mix, names_mix)}
    print(f"  Признаков: числовых {X_num.shape[1]}, во втором представлении {X_mix.shape[1]}")

    summary, var_rows, load_rows, pc_rows, emb_store = [], [], [], [], {}

    # --- 1. PCA ---
    pca_scores = {}
    for vname, (X, names) in views.items():
        nc = min(DIMRED_PCA_COMPONENTS, X.shape[1], len(X) - 1)
        pca = PCA(n_components=nc, random_state=DIMRED_SEED).fit(X)
        Z = pca.transform(X)
        pca_scores[vname] = Z
        cum = np.cumsum(pca.explained_variance_ratio_)
        for i, (r, c) in enumerate(zip(pca.explained_variance_ratio_, cum), 1):
            var_rows.append({"view": vname, "component": i, "explained_ratio": r, "cumulative": c})
        for i in range(min(5, nc)):
            comp = pca.components_[i]
            for j in np.argsort(-np.abs(comp))[:8]:
                load_rows.append({"view": vname, "component": i + 1, "feature": names[j], "loading": float(comp[j])})
            pc_rows.append({"view": vname, "component": i + 1,
                            "explained_ratio": float(pca.explained_variance_ratio_[i]),
                            "rank_biserial_with_fraud": _rank_biserial(Z[:, i], y),
                            "r_pb_with_fraud": float(np.corrcoef(Z[:, i], y)[0, 1])})
        k80, k90, k95 = (int(np.searchsorted(cum, t) + 1) for t in (0.8, 0.9, 0.95))
        print(f"  PCA [{vname}]: компонент для 80/90/95% дисперсии: {k80}/{k90}/{k95} "
              f"(PC1 {pca.explained_variance_ratio_[0]:.1%}, PC2 {pca.explained_variance_ratio_[1]:.1%})")
        m = _knn_metrics(Z[:, :2], y, client); m.update({"method": "PCA, 2 компоненты", "view": vname})
        summary.append(m)
        m = _knn_metrics(Z, y, client); m.update({"method": f"PCA, {nc} компонент (опорное)", "view": vname})
        summary.append(m)
        emb_store[("PCA", vname)] = Z[:, :2]
    pd.DataFrame(var_rows).to_csv(OUTPUT_DIR / "pca_explained_variance.csv", index=False)
    pd.DataFrame(load_rows).to_csv(OUTPUT_DIR / "pca_loadings.csv", index=False)
    pd.DataFrame(pc_rows).to_csv(OUTPUT_DIR / "pca_components_vs_fraud.csv", index=False)

    # --- 2. PCA блоков коррелированных признаков (по всей обучающей выборке) ---
    block_rows = []
    yf = y_all.astype(float)
    for bname, bcols in DIMRED_BLOCKS.items():
        bcols = [c for c in bcols if c in df.columns]
        if len(bcols) < 2:
            continue
        B = df[bcols].to_numpy(dtype=float)
        ok = np.isfinite(B).all(axis=1)
        B, yb = B[ok], y_all[ok]
        Bz = (B - B.mean(axis=0)) / B.std(axis=0)
        C = np.corrcoef(Bz, rowvar=False)
        vals, vecs = np.linalg.eigh(C)
        order = np.argsort(vals)[::-1]
        vals, vecs = vals[order], vecs[:, order]
        pc1 = Bz @ vecs[:, 0]
        if vecs[:, 0].sum() < 0:
            pc1, vecs[:, 0] = -pc1, -vecs[:, 0]
        row = {"block": bname, "pc1_explained_ratio": float(vals[0] / vals.sum()),
               "r_pb_pc1": float(np.corrcoef(pc1, yb)[0, 1]),
               "rank_biserial_pc1": _rank_biserial(pc1, yb)}
        for c, w in zip(bcols, vecs[:, 0]):
            row[f"pc1_loading[{c}]"] = float(w)
            row[f"r_pb[{c}]"] = float(np.corrcoef(Bz[:, bcols.index(c)], yb)[0, 1])
            row[f"rank_biserial[{c}]"] = _rank_biserial(B[:, bcols.index(c)], yb)
        block_rows.append(row)
        print(f"  Блок «{bname}»: PC1 объясняет {row['pc1_explained_ratio']:.1%} дисперсии, "
              f"r_pb(PC1, фрод) = {row['r_pb_pc1']:.4f}")
    pd.DataFrame(block_rows).to_csv(OUTPUT_DIR / "pca_correlated_blocks.csv", index=False)

    # --- Рисунок PCA: объяснённая дисперсия и проекция PC1-PC2 ---
    vr = pd.DataFrame(var_rows)
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for i, vname in enumerate(views):
        v = vr[vr["view"] == vname]
        ax = axes[0, i]
        ax.bar(v["component"], v["explained_ratio"] * 100, color="#4C72B0", label="по компоненте")
        ax.plot(v["component"], v["cumulative"] * 100, color="#DD8452", marker="o", ms=3, label="накопленная")
        ax.set_title(f"Объяснённая дисперсия: {vname}", fontsize=10)
        ax.set_xlabel("Главная компонента"); ax.set_ylabel("% дисперсии"); ax.legend(frameon=False)
        Z = pca_scores[vname]
        ax = axes[1, i]
        ax.scatter(Z[y == 0, 0], Z[y == 0, 1], s=2, alpha=0.35, color=PALETTE["legitimate"], label="легитимные")
        ax.scatter(Z[y == 1, 0], Z[y == 1, 1], s=3, alpha=0.6, color=PALETTE["fraud"], label="фрод")
        ax.set_title(f"PCA, PC1-PC2: {vname}", fontsize=10); ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
        ax.legend(markerscale=4, frameon=False)
    plt.tight_layout(); plt.savefig(OUTPUT_DIR / "pca_overview.png", bbox_inches="tight"); plt.close()

    # --- Подсветка топ-клиентов (для рисунков) ---
    top_clients = pd.Series(client).value_counts().index[:DIMRED_TOP_CLIENTS].tolist()
    cmap = plt.get_cmap("tab10")
    chan_colors = {"Online Transaction": "#DD8452", "Chip Transaction": "#55A868", "Swipe Transaction": "#4C72B0"}

    def plot_embedding(fname, title, embs, yy, ch, cl):
        """
        embs: {view: (n,2)}; строки - представления, столбцы: класс / доля фрода в ячейке /
        способ оплаты / клиенты. Редкие группы рисуются поверх частых, размер маркеров
        одинаковый, чтобы порядок наложения не искажал впечатление о плотности.
        """
        fig, axes = plt.subplots(len(embs), 4, figsize=(21, 5 * len(embs)), squeeze=False)
        for r, (vname, E) in enumerate(embs.items()):
            ax = axes[r, 0]
            ax.scatter(E[yy == 0, 0], E[yy == 0, 1], s=2, alpha=0.35, color=PALETTE["legitimate"], label="легитимные")
            ax.scatter(E[yy == 1, 0], E[yy == 1, 1], s=2, alpha=0.6, color=PALETTE["fraud"], label="фрод")
            ax.set_title(f"{vname}\nкласс (фрод поверх)", fontsize=10); ax.legend(markerscale=4, frameon=False, loc="best")
            ax = axes[r, 1]
            hb = ax.hexbin(E[:, 0], E[:, 1], C=yy.astype(float), reduce_C_function=np.mean,
                           gridsize=45, mincnt=5, cmap="Reds", vmin=0, vmax=min(1.0, 5 * yy.mean()))
            fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.02, label="доля фрода в ячейке")
            ax.set_title(f"доля фрода в ячейке (≥5 точек); в выборке {yy.mean():.0%}", fontsize=10)
            ax = axes[r, 2]
            order = pd.Series(ch).value_counts().index.tolist()          # частые первыми, редкие поверх
            for name in order:
                m = ch == name
                ax.scatter(E[m, 0], E[m, 1], s=2, alpha=0.4, color=chan_colors.get(name, "#999999"),
                           label=f"{name.replace(' Transaction', '')} ({m.mean():.0%})")
            ax.set_title("способ оплаты (редкие поверх)", fontsize=10); ax.legend(markerscale=4, frameon=False, loc="best")
            ax = axes[r, 3]
            other = ~np.isin(cl, top_clients)
            ax.scatter(E[other, 0], E[other, 1], s=1.5, alpha=0.2, color="#bbbbbb", label="остальные клиенты")
            for i, c in enumerate(top_clients):
                m = cl == c
                ax.scatter(E[m, 0], E[m, 1], s=3, alpha=0.7, color=cmap(i), label=f"клиент {c}")
            ax.set_title(f"{DIMRED_TOP_CLIENTS} самых частых клиентов выборки", fontsize=10)
            ax.legend(markerscale=4, frameon=False, fontsize=7, loc="best")
            for a in axes[r]:
                a.set_xticks([]); a.set_yticks([])
        fig.suptitle(title, fontsize=12)
        plt.tight_layout(); plt.savefig(OUTPUT_DIR / fname, bbox_inches="tight"); plt.close()

    # --- 3a. UMAP ---
    if umap is not None:
        embs = {}
        for vname, (X, _) in views.items():
            t0 = time.time()
            E = umap.UMAP(n_neighbors=DIMRED_UMAP_NEIGHBORS, min_dist=DIMRED_UMAP_MIN_DIST,
                          random_state=DIMRED_SEED).fit_transform(X)
            m = _knn_metrics(E, y, client); m.update({"method": "UMAP, 2D", "view": vname, "seconds": time.time() - t0})
            summary.append(m); embs[vname] = E
            print(f"  UMAP [{vname}]: обогащение фродом соседей {m['fraud_enrichment']:.2f}, "
                  f"доля соседей того же клиента {m['same_client_share']:.2f} "
                  f"(случайно {m['same_client_expected_random']:.3f}), {m['seconds']:.0f} с")
        plot_embedding("umap_embedding.png",
                       f"UMAP (n_neighbors={DIMRED_UMAP_NEIGHBORS}, min_dist={DIMRED_UMAP_MIN_DIST}), "
                       f"{len(y):,} точек, фрод {y.mean():.0%} (завышено для визуализации)", embs, y, chan, client)
        has_err = s["errors"].notna().to_numpy()
        pts = []
        for vname, E in embs.items():
            pts.append(pd.DataFrame({"view": vname, "x": E[:, 0], "y": E[:, 1], "is_fraud": y,
                                     "client_id": client, "use_chip": chan, "mcc": s["mcc"].astype(str).to_numpy(),
                                     "has_error": has_err.astype(int)}))
        pts = pd.concat(pts, ignore_index=True)
        pts.to_csv(OUTPUT_DIR / "umap_embedding_points.csv", index=False)
        _profile_embedding_clusters(pts, "UMAP")

    # --- 3b. t-SNE (меньшая подвыборка) ---
    sub = draw(DIMRED_TSNE_N_FRAUD, DIMRED_TSNE_N_LEGIT)
    s2 = df[cols].iloc[sub].reset_index(drop=True)
    y2 = s2["is_fraud"].to_numpy().astype(int)
    client2, chan2 = s2["client_id"].to_numpy(), s2["use_chip"].astype(str).to_numpy()
    X2_num, X2_mix, _, _ = _dimred_features(s2)
    embs = {}
    for vname, X in zip(views, (X2_num, X2_mix)):
        t0 = time.time()
        Xr = PCA(n_components=min(DIMRED_PCA_COMPONENTS, X.shape[1]), random_state=DIMRED_SEED).fit_transform(X)
        E = TSNE(n_components=2, perplexity=min(DIMRED_TSNE_PERPLEXITY, (len(Xr) - 1) / 3),
                 init="pca", random_state=DIMRED_SEED, n_jobs=-1).fit_transform(Xr)
        m = _knn_metrics(E, y2, client2); m.update({"method": "t-SNE, 2D", "view": vname, "seconds": time.time() - t0})
        summary.append(m); embs[vname] = E
        print(f"  t-SNE [{vname}]: обогащение фродом соседей {m['fraud_enrichment']:.2f}, "
              f"доля соседей того же клиента {m['same_client_share']:.2f} "
              f"(случайно {m['same_client_expected_random']:.3f}), {m['seconds']:.0f} с")
    pd.DataFrame({"view": np.repeat(list(embs), len(y2)),
                  "x": np.concatenate([E[:, 0] for E in embs.values()]),
                  "y": np.concatenate([E[:, 1] for E in embs.values()]),
                  "is_fraud": np.tile(y2, len(embs)), "client_id": np.tile(client2, len(embs)),
                  "use_chip": np.tile(chan2, len(embs))}).to_csv(OUTPUT_DIR / "tsne_embedding_points.csv", index=False)
    plot_embedding("tsne_embedding.png",
                   f"t-SNE (perplexity={DIMRED_TSNE_PERPLEXITY}, предварительно PCA-{DIMRED_PCA_COMPONENTS}), "
                   f"{len(y2):,} точек, фрод {y2.mean():.0%} (завышено для визуализации)", embs, y2, chan2, client2)

    out = pd.DataFrame(summary)
    out["n_points"] = out["method"].map(lambda m: len(y2) if m.startswith("t-SNE") else len(y))
    out["fraud_share_in_sample"] = out["method"].map(lambda m: y2.mean() if m.startswith("t-SNE") else y.mean())
    out = out[["method", "view", "n_points", "fraud_share_in_sample", "fraud_enrichment",
               "enrichment_expected_client_only", "same_client_share", "same_client_expected_random",
               "fraud_pts_same_client_nbr_share", "fraud_share_among_same_client_nbrs",
               "fraud_share_among_other_client_nbrs", "legit_pts_fraud_share_among_nbrs"]
              + (["seconds"] if "seconds" in out else [])]
    out.to_csv(OUTPUT_DIR / "dimred_summary.csv", index=False)
    print("  Сохранено: pca_overview.png, pca_*.csv, umap_embedding.png, tsne_embedding.png, dimred_summary.csv")


# =============================================================================
# ОБЛАСТИ АНАЛИЗА
# =============================================================================

SCOPE_NAMES = ("full", "train", "test")

# Какие шаги в каких областях запускаются по умолчанию:
#   full  - описание датасета целиком и сравнение train/test (шаги 15, 23 имеют смысл только здесь);
#   train - анализ для гипотез и решений об инженерии признаков.
# Область test повторяет шаги, у которых есть train; запускается только явно.
FULL_ONLY_STEPS = {15, 23}
# Шаги, которые не повторяются в области test (преобразования обучаются только на train).
NO_TEST_STEPS = {24}
FULL_AND_TRAIN_STEPS = {2, 3, 4, 5, 13}


def default_scopes(step_number: int) -> tuple:
    if step_number in FULL_ONLY_STEPS:
        return ("full",)
    if step_number in FULL_AND_TRAIN_STEPS:
        return ("full", "train")
    return ("train",)


def set_scope(scope: str) -> None:
    """Направляет вывод шагов в eda_output/<область>/."""
    global OUTPUT_DIR
    OUTPUT_DIR = BASE_OUTPUT_DIR / scope
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def scope_frame(df: pd.DataFrame, scope: str) -> pd.DataFrame:
    """
    Часть датасета для области анализа. df отсортирован по дате, поэтому train -
    это префикс, test - суффикс. Train берётся без копирования данных (shallow copy).
    """
    if scope == "full":
        return df
    k = int(np.searchsorted(df["date"].to_numpy(), TEST_START_DATE.to_datetime64(), side="left"))
    if scope == "train":
        return df.iloc[:k].copy(deep=False)
    return df.iloc[k:].reset_index(drop=True)


# =============================================================================
# ТОЧКА ВХОДА
# =============================================================================

if __name__ == "__main__":

    import sys

    STEPS = [
        (2, basic_info), (3, missing_values), (4, class_balance), (5, fraud_over_time),
        (6, amount_distribution), (7, numeric_distributions), (8, categorical_fraud_rates),
        (9, correlation_matrix), (10, time_patterns), (11, payment_method_over_time),
        (12, mcc_risk_over_time), (13, volume_vs_fraud_over_time), (14, mcc_volume_vs_fraud),
        (15, mcc_fraud_over_time_stacked), (16, mcc_by_channel), (17, errors_vs_fraud),
        (18, static_attributes_check), (19, age_vs_fraud), (20, merchants_vs_fraud),
        (21, clients_fraud_table), (22, merchant_time_profile), (23, split_description),
        (24, dimensionality_reduction),
    ]
    known_steps = {n for n, _ in STEPS}

    # Аргументы: области (full / train / test) и номера шагов в любом порядке.
    args = sys.argv[1:]
    bad = [a for a in args if not a.isdigit() and a not in SCOPE_NAMES]
    if bad:
        sys.exit(f"Неизвестные аргументы: {bad}. Допустимо: {', '.join(SCOPE_NAMES)} и номера шагов.")
    only = {int(a) for a in args if a.isdigit()}
    if only - known_steps:
        sys.exit(f"Неизвестные шаги: {sorted(only - known_steps)}")
    requested = [s for s in SCOPE_NAMES if s in args]
    run_scopes = requested or ["full", "train"]       # test запускается только явно

    df = load_and_merge()
    if df["date"].isna().any() or not df["date"].is_monotonic_increasing:
        sys.exit("Ожидается, что даты заполнены и df отсортирован по дате.")

    for scope in run_scopes:
        todo = []
        for number, step in STEPS:
            allowed = scope in default_scopes(number) or (
                scope == "test" and "train" in default_scopes(number) and number not in NO_TEST_STEPS)
            if only and number not in only:
                continue
            if not allowed:
                if only:
                    print(f"[SKIP] шаг {number} не предназначен для области {scope}")
                continue
            todo.append((number, step))
        if not todo:
            continue

        if scope == "test":
            print("\n" + "!" * 78)
            print("! Область test: запускать ПОСЛЕ обучения моделей. Результаты служат для объяснения")
            print("! расхождений train и test; на их основании признаки менять нельзя.")
            print("!" * 78)

        set_scope(scope)
        part = scope_frame(df, scope)
        print(f"\n{'=' * 78}\nОБЛАСТЬ: {scope} | строк: {len(part):,} | "
              f"период: {part['date'].min().date()} … {part['date'].max().date()} | фрода: {int(part['is_fraud'].sum()):,}"
              f"\nПапка результатов: {OUTPUT_DIR.resolve()}\n{'=' * 78}")
        for number, step in todo:
            step(part)
        if scope != "full":
            del part

    print(f"\n[DONE] Результаты EDA сохранены в папке: {BASE_OUTPUT_DIR.resolve()} "
          f"(подпапки: {', '.join(run_scopes)})")