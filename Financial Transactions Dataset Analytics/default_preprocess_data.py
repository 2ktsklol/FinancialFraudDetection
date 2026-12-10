"""
default_preprocess_data.py
==========================
Стандартная предобработка — общая основа для всех экспериментов
(базовый, FE, SMOTE, FE + SMOTE). Модель: XGBoost.

Минимальный набор преобразований, необходимых для подачи данных в модель.
Предобработка НЕ создаёт новых признаков и НЕ выполняет их отбор (это инженерия
признаков, эксперименты 2 и 4):
    1. объединение файлов; транзакции без метки исключаются; «Yes»/«No» -> 1/0;
    2. денежные значения ($) -> float; отрицательные суммы (возвраты) сохраняются;
    3. expires / acct_open_date (ММ/ГГГГ) -> год;
    4. исключение идентификаторов и уникальных реквизитов, константы, дублей;
    5. исключение даты транзакции (используется только для разбиения и окон
       валидации), города и индекса мерчанта (merchant_city, zip — их обработка
       относится к инженерии признаков); merchant_state остаётся категориальным
       признаком (штат США или страна; пропуск — онлайн-операция);
    6. errors -> 7 бинарных признаков (Multi-Hot Encoding);
    7. устойчивая сортировка по дате и временное разбиение train / test;
    8. исключение из TRAIN месяцев без размеченного фрода (очистка качества
       меток, решение по результатам EDA); test не изменяется;
    9. страховочное заполнение пропусков в числовых признаках медианой train.

Почему исключаются месяцы без фрода: они идут сплошными блоками (5 периодов,
39 из 96 месяцев train), а при ~75 тыс. транзакций в месяц и среднем уровне фрода
вероятность случайно получить месяц без единого фрода ничтожна. Значит, это
структурный пробел разметки или генерации данных, а метки «легитимная» в эти
месяцы не отражают тот же процесс, что в test (в test фрод есть во всех месяцах).

Результат — общий датасет из 31 признака (17 числовых + 7 errors + 7 категориальных
в исходном виде). Категориальные признаки подаются в XGBoost без преобразования
в числа (Native Categorical Handling, см. model_encoders.py).

Сохраняемые файлы (папка датасета, по умолчанию dataset_v3):
    train.parquet / test.parquet   date, is_fraud + 31 признак (train — без месяцев без фрода)
    months_train.csv               все месяцы train: транзакции, фрод, исключён ли месяц
    excluded_months.csv            исключённые периоды (сплошные блоки месяцев)
    split_summary.csv              размеры выборок до и после очистки, доля фрода, период
    features.csv                   31 признак на входе XGBoost (приложение)
    categories_train_vs_test.csv   категории train и test, новые категории в test
    excluded_columns.csv           исключённые столбцы и причины
    preview.csv                    строки датасета для просмотра
    README.txt

Публичный интерфейс:
    prepare_data(test_cutoff_year, dataset_dir, full_csv) -> PreparedData
    load_prepared_data(dataset_dir) -> PreparedData   (чтение сохранённого датасета)
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from model_encoders import (
    CATEGORICAL_FEATURES, COMMON_FEATURES, ERROR_FEATURES, ERROR_TYPES, ENC_MULTI_HOT,
    NUMERIC_FEATURES, XGBEncoder,
)

try:  # Parquet — основной формат датасета (pip install pyarrow)
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = pq = None

DATASET_VERSION = "v3"                  # v3: v2 + merchant_state как категориальный признак
                                        # (v2: XGBoost, train без месяцев без фрода)
EXCLUDE_ZERO_FRAUD_MONTHS = True        # исключать из train месяцы без размеченного фрода


# =============================================================================
# 1. ИСКЛЮЧАЕМЫЕ СТОЛБЦЫ
# =============================================================================

EXCLUDED_COLUMNS = [
    ("id", "идентификатор транзакции: числовое значение не несёт смысла"),
    ("client_id", "идентификатор клиента: числовое значение не несёт смысла; клиенты train и test "
                  "совпадают — модель запоминала бы отдельных клиентов"),
    ("card_id", "идентификатор карты: то же, что client_id"),
    ("card_client_id", "точный дубль client_id"),
    ("merchant_id", "идентификатор мерчанта: числовое значение не несёт смысла; запоминание мерчантов"),
    ("user_address", "уникальная строка-адрес, фактически идентификатор клиента"),
    ("card_card_number", "номер карты — уникальный реквизит"),
    ("card_cvv", "CVV — случайный реквизит карты"),
    ("card_card_on_dark_web", "константа («No» у всех записей)"),
    ("mcc_description", "дубль mcc"),
    ("date", "используется только для разбиения и окон валидации: даты test вне диапазона train "
             "(час/день недели — инженерия признаков)"),
    ("merchant_city", "высокая кардинальность; обработка географии — инженерия признаков"),
    ("zip", "высокая кардинальность, хранится как float (ведущие нули потеряны); география — инженерия признаков"),
    ("errors", f"заменён 7 бинарными признаками err_* ({ENC_MULTI_HOT})"),
    ("card_expires", "заменён годом card_expires_year"),
    ("card_acct_open_date", "заменён годом card_acct_open_year"),
]

TRANSACTION_USECOLS = ["id", "date", "client_id", "card_id", "amount", "use_chip", "merchant_state",
                       "mcc", "errors"]
USER_MONEY = ("per_capita_income", "yearly_income", "total_debt")
USER_CATEGORICAL = ("gender",)
CARD_CATEGORICAL = ("card_brand", "card_type", "has_chip")


def _log(msg: str = "") -> None:
    print(msg, flush=True)


def read_transactions(path: str, extra_cols=()) -> pd.DataFrame:
    """Чтение transactions_data.csv: нужные столбцы и экономные типы."""
    cols = list(TRANSACTION_USECOLS) + [c for c in extra_cols if c not in TRANSACTION_USECOLS]
    return pd.read_csv(path, usecols=cols,
                       dtype={"use_chip": "category", "merchant_state": "category", "errors": "string"})


def _money_to_float(s: pd.Series) -> pd.Series:
    """'$1,234.50' / '$-77.00' -> float. Пропуски остаются NaN."""
    return pd.to_numeric(s.astype("string").str.replace(r"[\$,]", "", regex=True), errors="coerce").astype(float)


# =============================================================================
# 2. ЗАГРУЗКА И ОБЪЕДИНЕНИЕ
# =============================================================================

def load_and_merge(transactions_path: str, users_path: str, cards_path: str,
                   mcc_path: str, labels_path: str,
                   transactions: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """
    Ключи: transactions.client_id -> users.id, transactions.card_id -> cards.id.
    Метки присоединяются по transactions.id; транзакции без метки отбрасываются.
    Небольшие таблицы users и cards очищаются ДО объединения.
    transactions — уже прочитанная таблица транзакций (столбцы TRANSACTION_USECOLS); если не
    задана, читается из transactions_path.
    """
    _log("[STEP 1] Загрузка и объединение файлов...")
    t0 = time.time()

    if transactions is None:
        transactions = read_transactions(transactions_path)
    users = pd.read_csv(users_path)
    cards = pd.read_csv(cards_path)
    with open(mcc_path, "r", encoding="utf-8") as f:
        mcc_codes = json.load(f)
    with open(labels_path, "r", encoding="utf-8") as f:
        labels_raw = json.load(f)["target"]

    _log(f"  transactions : {transactions.shape} (прочитаны только нужные столбцы)")
    _log(f"  users        : {users.shape}")
    _log(f"  cards        : {cards.shape}")
    _log(f"  labels       : {len(labels_raw):,} записей")

    lab = pd.Series(labels_raw)
    del labels_raw
    lab.index = lab.index.astype(np.int64)
    lab = (lab.astype(str).str.strip().str.lower() == "yes").astype(np.int8)
    transactions["is_fraud"] = transactions["id"].map(lab)
    n_before = len(transactions)
    transactions = transactions[transactions["is_fraud"].notna()].copy()
    transactions["is_fraud"] = transactions["is_fraud"].astype(np.int8)
    del lab
    _log(f"  Транзакций с меткой: {len(transactions):,} из {n_before:,} (без метки исключены)")

    transactions["mcc"] = transactions["mcc"].astype(np.int16)

    users = users.rename(columns={"id": "client_id"})
    for col in USER_MONEY:
        users[col] = _money_to_float(users[col])
    for col in USER_CATEGORICAL:
        users[col] = users[col].astype("category")
    users.columns = ["client_id"] + [f"user_{c}" for c in users.columns[1:]]

    cards = cards.rename(columns={"id": "card_id", "client_id": "card_client_id"})
    cards["credit_limit"] = _money_to_float(cards["credit_limit"])
    for src, dst in (("expires", "expires_year"), ("acct_open_date", "acct_open_year")):
        parsed = pd.to_datetime(cards[src], format="%m/%Y", errors="coerce")
        n_bad = int(parsed.isna().sum() - cards[src].isna().sum())
        if n_bad:
            _log(f"  [ВНИМАНИЕ] {src}: нераспознанных дат {n_bad} — станут пропусками")
        cards[dst] = parsed.dt.year
    cards = cards.drop(columns=["expires", "acct_open_date"])
    for col in CARD_CATEGORICAL:
        cards[col] = cards[col].astype("category")
    cards.columns = ["card_id", "card_client_id"] + [f"card_{c}" for c in cards.columns[2:]]

    df = transactions.merge(users, on="client_id", how="left").merge(cards, on="card_id", how="left")
    del transactions

    n_no_user = int(df["user_credit_score"].isna().sum())
    n_no_card = int(df["card_card_brand"].isna().sum())
    n_foreign = int((df["card_client_id"] != df["client_id"]).sum())
    _log(f"  Не найден клиент: {n_no_user:,}; не найдена карта: {n_no_card:,}; "
         f"карта другого клиента: {n_foreign:,}")
    _log(f"  Итоговый датасет после объединения: {df.shape}")
    _log(f"  Фрод: {int(df['is_fraud'].sum()):,} ({df['is_fraud'].mean() * 100:.3f}%)")
    _log(f"  [время: {time.time() - t0:.0f} с]")
    return df, mcc_codes


# =============================================================================
# 3. ОЧИСТКА (преобразования без обучения на данных)
# =============================================================================

def preprocess(df: pd.DataFrame, extra=()) -> pd.DataFrame:
    """amount -> float; errors -> 7 индикаторов; дата — только для разбиения; 31 признак."""
    _log("\n[STEP 2] Очистка данных...")

    df["amount"] = _money_to_float(df["amount"]).astype(np.float32)
    n_nonpos = int((df["amount"] <= 0).sum())
    _log(f"  amount: операций с суммой <= 0 (возвраты и нулевые): {n_nonpos:,} — сохранены как есть")

    err = df["errors"]
    has = err.notna().to_numpy()
    e = err[has].astype(str)
    uniq = e.unique()
    components = {c.strip() for u in uniq for c in u.split(",")}
    unknown = sorted(components - set(ERROR_TYPES))
    if unknown:
        _log(f"  [ВНИМАНИЕ] в errors есть типы вне списка ERROR_TYPES: {unknown} — "
             f"они не попадут ни в один признак")
    for t, name in zip(ERROR_TYPES, ERROR_FEATURES):
        match = [u for u in uniq if t in [c.strip() for c in u.split(",")]]
        col = np.zeros(len(df), dtype=np.int8)
        col[has] = e.isin(match).to_numpy().astype(np.int8)
        df[name] = col
    n_multi = int(sum(e.isin([u for u in uniq if "," in u])))
    _log(f"  errors -> {len(ERROR_FEATURES)} признаков ({ENC_MULTI_HOT}): записей с ошибкой {int(has.sum()):,} "
         f"({has.mean():.2%}); из них с несколькими ошибками {n_multi:,}; уникальных значений {len(uniq)}")

    ms = df["merchant_state"]
    _log(f"  merchant_state: значений {ms.nunique()}, пропусков (онлайн) {int(ms.isna().sum()):,} "
         f"({ms.isna().mean():.2%}) — категориальный признак")

    df["_date_for_split"] = pd.to_datetime(df["date"], errors="coerce")
    if df["_date_for_split"].isna().any():
        raise ValueError("Есть нераспознанные даты транзакций")

    keep = ["_date_for_split", "is_fraud"] + COMMON_FEATURES + [c for c in extra if c not in COMMON_FEATURES]
    missing = [c for c in keep if c not in df.columns]
    if missing:
        raise KeyError(f"Нет ожидаемых столбцов: {missing}")
    df.drop(columns=[c for c in df.columns if c not in keep], inplace=True)
    df = df[keep]
    _log(f"  Признаков общего датасета: {len(COMMON_FEATURES)} "
         f"(числовых {len(NUMERIC_FEATURES)}, errors {len(ERROR_FEATURES)}, "
         f"категориальных {len(CATEGORICAL_FEATURES)})")
    return df


# =============================================================================
# 4. ВРЕМЕННОЕ РАЗБИЕНИЕ И ИСКЛЮЧЕНИЕ МЕСЯЦЕВ БЕЗ ФРОДА
# =============================================================================

def _part_stats(part: pd.DataFrame) -> str:
    d = part["_date_for_split"]
    return (f"{len(part):,} записей | {d.min().date()} — {d.max().date()} | "
            f"фрод: {int(part['is_fraud'].sum()):,} ({part['is_fraud'].mean() * 100:.4f}%)")


def time_split(df: pd.DataFrame, test_cutoff_year: int = 2018) -> tuple[pd.DataFrame, pd.DataFrame]:
    """train: до test_cutoff_year, test: начиная с test_cutoff_year. Сортировка устойчивая."""
    _log(f"\n[STEP 3] Временное разбиение (test >= {test_cutoff_year})...")
    df = df.sort_values("_date_for_split", kind="mergesort").reset_index(drop=True)
    year = df["_date_for_split"].dt.year
    train_df = df[year < test_cutoff_year].reset_index(drop=True)
    test_df = df[year >= test_cutoff_year].reset_index(drop=True)
    _log(f"  Train: {_part_stats(train_df)}")
    _log(f"  Test : {_part_stats(test_df)}")
    return train_df, test_df


def months_table(part: pd.DataFrame) -> pd.DataFrame:
    """По месяцам: число транзакций и фрода."""
    m = part["_date_for_split"].dt.to_period("M")
    t = part.groupby(m, observed=True)["is_fraud"].agg(transactions="size", fraud="sum").reset_index()
    t = t.rename(columns={"_date_for_split": "month"})
    t["fraud"] = t["fraud"].astype(int)
    t["fraud_rate_pct"] = (t["fraud"] / t["transactions"] * 100).round(4)
    return t


def exclude_zero_fraud_months(train_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Исключает из train месяцы без размеченного фрода.
    Возвращает (очищенный train, таблица всех месяцев train, таблица исключённых периодов).
    """
    _log("\n[STEP 4] Исключение из train месяцев без размеченного фрода...")
    mt = months_table(train_df)
    mt["excluded"] = mt["fraud"] == 0

    # Сплошные периоды исключённых месяцев (для отчёта)
    blocks, cur = [], None
    for _, r in mt.iterrows():
        if r["excluded"]:
            if cur is None:
                cur = {"from": r["month"], "to": r["month"], "months": 0, "transactions": 0}
            cur["to"] = r["month"]
            cur["months"] += 1
            cur["transactions"] += int(r["transactions"])
        elif cur is not None:
            blocks.append(cur)
            cur = None
    if cur is not None:
        blocks.append(cur)
    blocks = pd.DataFrame(blocks, columns=["from", "to", "months", "transactions"])
    for c in ("from", "to"):
        blocks[c] = blocks[c].astype(str)

    n_months, n_excl = len(mt), int(mt["excluded"].sum())
    if not EXCLUDE_ZERO_FRAUD_MONTHS or n_excl == 0:
        _log(f"  Месяцев без фрода: {n_excl} из {n_months} — исключение "
             f"{'выключено' if not EXCLUDE_ZERO_FRAUD_MONTHS else 'не требуется'}")
        return train_df, mt, blocks

    excluded = set(mt.loc[mt["excluded"], "month"])
    m = train_df["_date_for_split"].dt.to_period("M")
    keep = ~m.isin(excluded).to_numpy()
    n_before = len(train_df)
    clean = train_df[keep].reset_index(drop=True)

    # Проверка: исключаются только легитимные транзакции
    lost_fraud = int(train_df["is_fraud"].sum() - clean["is_fraud"].sum())
    if lost_fraud:
        raise RuntimeError(f"При исключении месяцев потерян фрод: {lost_fraud}")

    # Ожидаемое число фродов в месяце без фрода при среднем уровне фрода месяцев с фродом
    with_fraud = mt[~mt["excluded"]]
    rate = with_fraud["fraud"].sum() / with_fraud["transactions"].sum()
    expected = rate * mt.loc[mt["excluded"], "transactions"].median()
    _log(f"  Месяцев без фрода: {n_excl} из {n_months}, периоды:")
    for _, b in blocks.iterrows():
        _log(f"    {b['from']} — {b['to']}: {b['months']} мес., {b['transactions']:,} транзакций")
    _log(f"  Ожидаемое число фродов в таком месяце при среднем уровне {rate * 100:.3f}%: ~{expected:.0f}; "
         f"вероятность случайно получить 0 ≈ e^(-{expected:.0f}) — это структурный пробел, а не случайность")
    _log(f"  Исключено транзакций: {n_before - len(clean):,} ({(n_before - len(clean)) / n_before:.1%}), "
         f"все легитимные")
    _log(f"  Train после очистки: {_part_stats(clean)}; месяцев: {n_months - n_excl}")
    return clean, mt, blocks


# =============================================================================
# 5. ПРОПУСКИ, ТИПЫ, ПРОВЕРКА КАТЕГОРИЙ (по train)
# =============================================================================

def impute_numeric(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """Страховочное заполнение пропусков в числовых признаках медианой train."""
    _log("\n[STEP 5] Пропуски в числовых признаках (медиана train)...")
    medians = {c: float(train_df[c].median()) for c in NUMERIC_FEATURES}
    report = {}
    for name, part in (("train", train_df), ("test", test_df)):
        for c in NUMERIC_FEATURES:
            n = int(part[c].isna().sum())
            if n:
                report[(name, c)] = n
                part[c] = part[c].fillna(medians[c])
    if report:
        for (name, c), n in report.items():
            _log(f"  [{name}] {c}: заполнено {n:,} пропусков медианой {medians[c]:g}")
    else:
        _log("  Пропусков нет")
    return medians


def _compact_numeric(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Числовые признаки: целочисленные (по train и test) -> int32, остальные -> float32."""
    for c in NUMERIC_FEATURES:
        both = pd.concat([train_df[c], test_df[c]], ignore_index=True)
        v = both.to_numpy(dtype=np.float64)
        is_int = np.all(np.isfinite(v)) and np.all(v == np.rint(v)) and np.abs(v).max() < 2 ** 31
        dt = np.int32 if is_int else np.float32
        train_df[c] = train_df[c].astype(dt)
        test_df[c] = test_df[c].astype(dt)


def check_categories(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """Сравнивает наборы категорий train и test (новые категории в test — предупреждение)."""
    rows = []
    for c in CATEGORICAL_FEATURES:
        tr = set(train_df[c].dropna().unique().tolist())
        te_vals = test_df[c].dropna()
        new = sorted(set(te_vals.unique().tolist()) - tr, key=str)
        n_new = int(te_vals.isin(new).sum()) if new else 0
        rows.append({"feature": c, "train_categories": len(tr),
                     "test_categories": int(te_vals.nunique()),
                     "new_in_test": ", ".join(map(str, new)), "test_rows_with_new": n_new})
        if new:
            _log(f"  [ВНИМАНИЕ] {c}: в test есть категории, которых нет в train: {new} ({n_new:,} строк) — "
                 f"для XGBoost они станут пропуском")
    return pd.DataFrame(rows)


# =============================================================================
# 6. СОХРАНЕНИЕ ДАТАСЕТА
# =============================================================================

PREVIEW_RANDOM_ROWS = 1000
PREVIEW_FRAUD_ROWS = 300
WRITE_CHUNK_ROWS = 500_000


def _default_dataset_dir() -> Path:
    """Папка датасета: PREPROCESSED_DATA_DIR из config, иначе dataset_v3 рядом с
    DEFAULT_PREPROCESS_DATA, иначе внутри RESULT_DIR."""
    import config
    d = getattr(config, "PREPROCESSED_DATA_DIR", None)
    if d:
        return Path(d)
    p = getattr(config, "DEFAULT_PREPROCESS_DATA", None)
    if p:
        return Path(p).parent / f"dataset_{DATASET_VERSION}"
    return Path(config.RESULT_DIR) / f"dataset_{DATASET_VERSION}"


def _out_frame(part: pd.DataFrame, rows) -> pd.DataFrame:
    sub = part.iloc[rows]
    out = sub[["_date_for_split", "is_fraud"] + COMMON_FEATURES].rename(columns={"_date_for_split": "date"})
    return out.reset_index(drop=True)


def _write_split(part: pd.DataFrame, base: Path, full_csv: bool) -> list:
    written = []
    n = len(part)
    if pq is not None:
        path = base.with_suffix(".parquet")
        writer = None
        for i in range(0, n, WRITE_CHUNK_ROWS):
            table = pa.Table.from_pandas(_out_frame(part, slice(i, i + WRITE_CHUNK_ROWS)), preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(path, table.schema, compression="zstd")
            writer.write_table(table)
        writer.close()
        written.append(path)
    else:
        _log("  [ВНИМАНИЕ] pyarrow не установлен (pip install pyarrow): датасет сохраняется в CSV.GZ")
        path = base.with_suffix(".csv.gz")
        for k, i in enumerate(range(0, n, WRITE_CHUNK_ROWS)):
            _out_frame(part, slice(i, i + WRITE_CHUNK_ROWS)).to_csv(
                path, mode="w" if k == 0 else "a", header=(k == 0), index=False, compression="gzip")
        written.append(path)
    if full_csv:
        path = base.with_suffix(".csv")
        for k, i in enumerate(range(0, n, WRITE_CHUNK_ROWS)):
            _out_frame(part, slice(i, i + WRITE_CHUNK_ROWS)).to_csv(
                path, mode="w" if k == 0 else "a", header=(k == 0), index=False)
        written.append(path)
    return written


def _preview_positions(y: np.ndarray, rng: np.random.Generator):
    rnd = rng.choice(len(y), size=min(PREVIEW_RANDOM_ROWS, len(y)), replace=False)
    fraud_idx = np.flatnonzero(y == 1)
    frd = rng.choice(fraud_idx, size=min(PREVIEW_FRAUD_ROWS, len(fraud_idx)), replace=False)
    pos = np.union1d(rnd, frd)
    kind = np.where(np.isin(pos, rnd), "random", "fraud")
    return pos, kind


def _split_summary(parts: dict) -> pd.DataFrame:
    rows = []
    for name, part in parts.items():
        y = part["is_fraud"].to_numpy()
        dates = part["_date_for_split"]
        mt = months_table(part)
        rows.append({
            "split": name, "rows": len(y), "fraud": int(y.sum()), "legit": int(len(y) - y.sum()),
            "fraud_rate_pct": round(float(y.mean()) * 100, 4),
            "date_from": str(dates.min().date()), "date_to": str(dates.max().date()),
            "months": len(mt), "months_without_fraud": int((mt["fraud"] == 0).sum()),
        })
    return pd.DataFrame(rows)


def save_dataset(out_dir, train_df, test_df, train_raw_summary: pd.DataFrame, months: pd.DataFrame,
                 blocks: pd.DataFrame, cat_check: pd.DataFrame, full_csv: bool = False) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _log(f"\n[STEP 6] Сохранение датасета: {out}")
    t0 = time.time()

    written = _write_split(train_df, out / "train", full_csv) + _write_split(test_df, out / "test", full_csv)

    enc = XGBEncoder().fit(train_df[COMMON_FEATURES])
    enc.feature_info().to_csv(out / "features.csv", index=False, encoding="utf-8-sig")
    m = months.copy()
    m["month"] = m["month"].astype(str)
    m.to_csv(out / "months_train.csv", index=False, encoding="utf-8-sig")
    blocks.to_csv(out / "excluded_months.csv", index=False, encoding="utf-8-sig")
    cat_check.to_csv(out / "categories_train_vs_test.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(EXCLUDED_COLUMNS, columns=["column", "reason"]).to_csv(
        out / "excluded_columns.csv", index=False, encoding="utf-8-sig")
    split = pd.concat([train_raw_summary, _split_summary({"train": train_df, "test": test_df})],
                      ignore_index=True)
    split.to_csv(out / "split_summary.csv", index=False, encoding="utf-8-sig")

    rng = np.random.default_rng(42)
    parts = []
    for name, part in (("train", train_df), ("test", test_df)):
        pos, kind = _preview_positions(part["is_fraud"].to_numpy(), rng)
        meta = pd.DataFrame({"split": name, "row_in_split": pos, "sample_type": kind})
        parts.append(pd.concat([meta, _out_frame(part, pos)], axis=1))
    pd.concat(parts, ignore_index=True).to_csv(out / "preview.csv", index=False, encoding="utf-8-sig")

    (out / "README.txt").write_text(f"""Общий датасет {DATASET_VERSION} (стандартная предобработка, default_preprocess_data.py)
==========================================================================

Одинаков для всех экспериментов (базовый, FE, SMOTE, FE + SMOTE). Модель — XGBoost.
Категориальные признаки в исходном виде (тип category) — Native Categorical Handling.

Файлы данных: {", ".join(p.name for p in written)}
  Столбцы: date, is_fraud, затем {len(COMMON_FEATURES)} признаков: {len(NUMERIC_FEATURES)} числовых,
  {len(ERROR_FEATURES)} признаков errors ({ENC_MULTI_HOT}), {len(CATEGORICAL_FEATURES)} категориальных
  ({", ".join(CATEGORICAL_FEATURES)}).
  date и is_fraud признаками НЕ являются (date — только для разбиения и окон валидации).
  Чтение: default_preprocess_data.load_prepared_data(папка)

Train: исключены месяцы без размеченного фрода (months_train.csv, excluded_months.csv).
Test не изменялся.

Выборки:
{split.to_string(index=False)}

Исключённые периоды train:
{blocks.to_string(index=False)}

Прочее:
  features.csv                  признаки на входе XGBoost
  categories_train_vs_test.csv  категории train и test
  excluded_columns.csv          исключённые столбцы и причины
  preview.csv                   {PREVIEW_RANDOM_ROWS} случайных + до {PREVIEW_FRAUD_ROWS} фродовых строк каждой выборки
""", encoding="utf-8")

    _log("  Файлы:")
    for p in sorted(out.iterdir()):
        _log(f"    {p.name:<32} {p.stat().st_size / 1e6:>10.1f} МБ")
    _log(f"  [время: {time.time() - t0:.0f} с]")


# =============================================================================
# 7. ВЫСОКОУРОВНЕВЫЙ ИНТЕРФЕЙС
# =============================================================================

@dataclass
class PreparedData:
    train_df: pd.DataFrame       # 31 признак, строки по времени (train без месяцев без фрода)
    test_df: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    dates_train: np.ndarray      # datetime64, в том же порядке, что train_df
    dates_test: np.ndarray
    mcc_codes: dict = field(default_factory=dict)
    feature_names: list = field(default_factory=lambda: list(COMMON_FEATURES))


def prepare_data(test_cutoff_year: int = 2018, dataset_dir: str | None = None,
                 full_csv: bool = False) -> PreparedData:
    """Загрузка -> очистка -> разбиение -> исключение месяцев без фрода -> пропуски -> сохранение."""
    from config import TRANSACTIONS_PATH, USERS_PATH, CARDS_PATH, MCC_PATH, LABELS_PATH

    t0 = time.time()
    df_raw, mcc_codes = load_and_merge(TRANSACTIONS_PATH, USERS_PATH, CARDS_PATH, MCC_PATH, LABELS_PATH)
    df = preprocess(df_raw)
    del df_raw
    train_df, test_df = time_split(df, test_cutoff_year)
    del df

    raw_summary = _split_summary({"train (до исключения месяцев)": train_df})
    train_df, months, blocks = exclude_zero_fraud_months(train_df)

    impute_numeric(train_df, test_df)
    _compact_numeric(train_df, test_df)
    _log("\n[STEP 5b] Категории train и test...")
    cat_check = check_categories(train_df, test_df)
    _log(f"  Признаков на входе XGBoost: {len(COMMON_FEATURES)}")

    if dataset_dir:
        save_dataset(dataset_dir, train_df, test_df, raw_summary, months, blocks, cat_check, full_csv=full_csv)

    data = PreparedData(
        train_df=train_df[COMMON_FEATURES], test_df=test_df[COMMON_FEATURES],
        y_train=train_df["is_fraud"].to_numpy(dtype=np.int8), y_test=test_df["is_fraud"].to_numpy(dtype=np.int8),
        dates_train=train_df["_date_for_split"].to_numpy(), dates_test=test_df["_date_for_split"].to_numpy(),
        mcc_codes=mcc_codes,
    )
    _log(f"\n[ГОТОВО] общая длительность: {time.time() - t0:.0f} с")
    return data


def dataset_exists(dataset_dir) -> bool:
    d = Path(dataset_dir)
    return all((d / f"{s}.parquet").exists() or (d / f"{s}.csv.gz").exists() for s in ("train", "test"))


def load_prepared_data(dataset_dir: str, features: list | None = None) -> PreparedData:
    """Читает сохранённый датасет без повторной предобработки. features — состав признаков
    (по умолчанию 31 признак общего датасета; для эксперимента с FE — свой список)."""
    features = list(features) if features is not None else list(COMMON_FEATURES)
    d = Path(dataset_dir)

    def read(split):
        if (d / f"{split}.parquet").exists():
            df = pd.read_parquet(d / f"{split}.parquet")
        elif (d / f"{split}.csv.gz").exists():
            df = pd.read_csv(d / f"{split}.csv.gz", parse_dates=["date"])
            for c in CATEGORICAL_FEATURES:
                df[c] = df[c].astype("category")
        else:
            raise FileNotFoundError(f"В {d} нет {split}.parquet / {split}.csv.gz "
                                    f"(датасет не создан или создан старой версией предобработки)")
        missing = [c for c in features if c not in df.columns]
        if missing:
            raise KeyError(f"В {split} ({d}) нет столбцов: {missing}")
        return df

    tr, te = read("train"), read("test")
    if EXCLUDE_ZERO_FRAUD_MONTHS:
        mt = months_table(tr.rename(columns={"date": "_date_for_split"}))
        if (mt["fraud"] == 0).any():
            raise ValueError(f"В train {d} есть месяцы без фрода: датасет создан старой версией "
                             f"предобработки — пересоздайте его (--rebuild)")
    mcc_codes = {}
    try:
        import config
        with open(config.MCC_PATH, "r", encoding="utf-8") as f:
            mcc_codes = json.load(f)
    except Exception:
        pass
    _log(f"[INFO] Датасет прочитан из {d}: train {tr.shape}, test {te.shape}")
    return PreparedData(
        train_df=tr[features], test_df=te[features],
        y_train=tr["is_fraud"].to_numpy(dtype=np.int8), y_test=te["is_fraud"].to_numpy(dtype=np.int8),
        dates_train=tr["date"].to_numpy(), dates_test=te["date"].to_numpy(), mcc_codes=mcc_codes,
        feature_names=features,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Стандартная предобработка и сохранение общего датасета")
    parser.add_argument("--out", default=None, help="папка для датасета (по умолчанию dataset_v3 из config)")
    parser.add_argument("--full-csv", action="store_true",
                        help="дополнительно сохранить полный датасет в CSV (несколько ГБ)")
    args = parser.parse_args()
    data = prepare_data(dataset_dir=args.out or _default_dataset_dir(), full_csv=args.full_csv)
    _log(f"\ntrain: {data.train_df.shape}, test: {data.test_df.shape}")