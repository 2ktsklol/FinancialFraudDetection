"""
default_preprocess_data.py
==========================
Стандартная предобработка — общая основа для всех экспериментов
(базовый, FE, SMOTE, FE + SMOTE) и всех алгоритмов (LR, Random Forest, XGBoost).

Минимальный набор преобразований, необходимых для подачи данных в модель.
Предобработка НЕ создаёт новых признаков, НЕ выполняет их отбор по выводам EDA и
НЕ использует метку класса (это инженерия признаков, эксперимент 2):
    1. объединение файлов; транзакции без метки исключаются; «Yes»/«No» -> 1/0;
    2. денежные значения ($) -> float; отрицательные суммы (возвраты) сохраняются;
    3. expires / acct_open_date (ММ/ГГГГ) -> год;
    4. исключение идентификаторов и уникальных реквизитов, константы, дублей;
    5. исключение даты транзакции (используется только для разбиения) и
       географии мерчанта (merchant_city, merchant_state, zip);
    6. errors -> 7 бинарных признаков (Multi-Hot Encoding);
    7. устойчивая сортировка по дате и временное разбиение train / test;
    8. страховочное заполнение пропусков в числовых признаках медианой train.

Результат — ОБЩИЙ датасет из 30 признаков (17 числовых + 7 errors + 6 категориальных
в исходном виде). Категориальные признаки кодируются под каждый алгоритм в
model_encoders.py, как шаг пайплайна модели:
    LR — 141 признак, Random Forest — 34, XGBoost — 30.
Для каждого алгоритма сохраняется csv с итоговым набором признаков (приложение В).

Сохраняемые файлы (папка датасета):
    exp1_train.parquet / exp1_test.parquet   общий датасет: date, is_fraud + 30 признаков
    exp1_features_common.csv                 30 признаков общего датасета
    exp1_features_lr.csv / _rf.csv / _xgb.csv   итоговые признаки для каждого алгоритма
    exp1_features_summary.csv                число признаков по логическим блокам и алгоритмам
    exp1_reference_categories.csv            опорные категории Dummy Encoding
    exp1_excluded_columns.csv                исключённые столбцы и причины
    exp1_split_summary.csv                   размеры выборок, доля фрода, период
    exp1_preview_common.csv                  строки общего датасета для просмотра
    exp1_preview_lr.csv / _rf.csv / _xgb.csv те же строки после кодирования под модель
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
    BLOCK_ORDER, CATEGORICAL_FEATURES, COMMON_FEATURES, ERROR_FEATURES, ERROR_TYPES,
    FEATURE_BLOCKS, FEATURE_DESCRIPTIONS, MODEL_TITLES, MODELS, NUMERIC_FEATURES,
    ENC_MULTI_HOT, ModelEncoder,
)

try:  # Parquet — основной формат полного датасета (pip install pyarrow)
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = pq = None


# =============================================================================
# 1. ИСКЛЮЧАЕМЫЕ СТОЛБЦЫ
# =============================================================================

# Столбцы, которые в датасет НЕ входят, и причина (лог + exp1_excluded_columns.csv)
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
    ("date", "используется только для разбиения: даты test вне диапазона train, календарь позволил бы "
             "запоминать периоды без фрода (час/день недели — инженерия признаков)"),
    ("merchant_city", "высокая кардинальность; обработка географии — инженерия признаков"),
    ("merchant_state", "высокая кардинальность, содержит не только штаты; пропуск = онлайн (дублирует use_chip)"),
    ("zip", "высокая кардинальность, хранится как float (ведущие нули потеряны); география — инженерия признаков"),
    ("errors", f"заменён 7 бинарными признаками err_* ({ENC_MULTI_HOT})"),
    ("card_expires", "заменён годом card_expires_year"),
    ("card_acct_open_date", "заменён годом card_acct_open_year"),
]

# Столбцы транзакций, которые достаточно прочитать из CSV
TRANSACTION_USECOLS = ["id", "date", "client_id", "card_id", "amount", "use_chip", "mcc", "errors"]

USER_MONEY = ("per_capita_income", "yearly_income", "total_debt")
USER_CATEGORICAL = ("gender",)
CARD_CATEGORICAL = ("card_brand", "card_type", "has_chip")


def _log(msg: str = "") -> None:
    print(msg, flush=True)


def _money_to_float(s: pd.Series) -> pd.Series:
    """'$1,234.50' / '$-77.00' -> float. Пропуски остаются NaN."""
    return pd.to_numeric(s.astype("string").str.replace(r"[\$,]", "", regex=True), errors="coerce").astype(float)


# =============================================================================
# 2. ЗАГРУЗКА И ОБЪЕДИНЕНИЕ
# =============================================================================

def load_and_merge(transactions_path: str, users_path: str, cards_path: str,
                   mcc_path: str, labels_path: str) -> tuple[pd.DataFrame, dict]:
    """
    Загружает файлы датасета и объединяет их.

    Ключи: transactions.client_id -> users.id, transactions.card_id -> cards.id.
    Метки присоединяются по transactions.id; транзакции без метки отбрасываются
    (неизвестный класс нельзя считать легитимным).

    Небольшие таблицы users (2 тыс. строк) и cards (6 тыс.) очищаются ДО
    объединения: на порядки быстрее, чем обрабатывать 8,9 млн строк. Категориальные
    поля сразу переводятся в тип category — это экономит память.
    """
    _log("[STEP 1] Загрузка и объединение файлов...")
    t0 = time.time()

    transactions = pd.read_csv(transactions_path, usecols=TRANSACTION_USECOLS,
                               dtype={"use_chip": "category", "errors": "string"})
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

    # --- Метки: Series {id -> 0/1}; inner join через map + фильтр ---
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

    # --- users: денежные поля -> float; категории -> category; префикс user_ ---
    users = users.rename(columns={"id": "client_id"})
    for col in USER_MONEY:
        users[col] = _money_to_float(users[col])
    for col in USER_CATEGORICAL:
        users[col] = users[col].astype("category")
    users.columns = ["client_id"] + [f"user_{c}" for c in users.columns[1:]]

    # --- cards: денежное поле -> float, даты ММ/ГГГГ -> год; префикс card_ ---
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

    # Проверки объединения: у всех транзакций найдены клиент и карта, карта принадлежит клиенту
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

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
        3.1  amount -> float (возвраты остаются отрицательными)
        3.2  errors -> 7 бинарных признаков err_* (Multi-Hot Encoding)
        3.3  дата сохраняется отдельно (_date_for_split) только для разбиения
        3.4  остаются только 30 признаков общего датасета + цель + дата
    """
    _log("\n[STEP 2] Очистка данных...")
    # Изменяется переданный DataFrame (без копии): датасет большой, копия заметно
    # повышает пик потребления памяти. Исходный df после вызова не используйте.

    # 3.1 сумма
    df["amount"] = _money_to_float(df["amount"]).astype(np.float32)
    n_nonpos = int((df["amount"] <= 0).sum())
    _log(f"  amount: операций с суммой <= 0 (возвраты и нулевые): {n_nonpos:,} — сохранены как есть")

    # 3.2 errors -> индикаторы. Пропуск = «ошибки не было» (все индикаторы 0).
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

    # 3.3 дата только для разбиения
    df["_date_for_split"] = pd.to_datetime(df["date"], errors="coerce")
    if df["_date_for_split"].isna().any():
        raise ValueError("Есть нераспознанные даты транзакций")

    # 3.4 оставляем только нужное
    keep = ["_date_for_split", "is_fraud"] + COMMON_FEATURES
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
# 4. ВРЕМЕННОЕ РАЗБИЕНИЕ
# =============================================================================

def time_split(df: pd.DataFrame, test_cutoff_year: int = 2018) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    train: транзакции ДО test_cutoff_year, test: начиная с test_cutoff_year.
    Сортировка устойчивая (mergesort), чтобы порядок строк с одинаковым временем
    был воспроизводим. Внутри train строки упорядочены по времени — на этом
    основан TimeSeriesSplit.
    """
    _log(f"\n[STEP 3] Временное разбиение (test >= {test_cutoff_year})...")
    df = df.sort_values("_date_for_split", kind="mergesort").reset_index(drop=True)
    year = df["_date_for_split"].dt.year
    train_df = df[year < test_cutoff_year].reset_index(drop=True)
    test_df = df[year >= test_cutoff_year].reset_index(drop=True)
    for name, part in (("Train", train_df), ("Test ", test_df)):
        d = part["_date_for_split"]
        _log(f"  {name}: {len(part):,} записей | {d.min().date()} — {d.max().date()} | "
             f"фрод: {int(part['is_fraud'].sum()):,} ({part['is_fraud'].mean() * 100:.3f}%)")

    m = train_df["_date_for_split"].dt.to_period("M")
    fraud_by_month = train_df.groupby(m)["is_fraud"].sum()
    _log(f"  Месяцев без размеченного фрода в train: {int((fraud_by_month == 0).sum())} из {len(fraud_by_month)}")
    return train_df, test_df


# =============================================================================
# 5. ПРОПУСКИ И ПРОВЕРКА КАТЕГОРИЙ (по train)
# =============================================================================

def impute_numeric(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """
    Страховочное заполнение пропусков в числовых признаках медианой train.
    После исключения столбцов пропусков быть не должно; если они есть — выводится,
    где и сколько. Медианы считаются только по train (без утечки).
    """
    _log("\n[STEP 4] Пропуски в числовых признаках (медиана train)...")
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
            _log(f"  [ВНИМАНИЕ] {c}: в test есть категории, которых нет в train: {new} ({n_new:,} строк). "
                 f"Dummy Encoding закодирует их как опорную, XGBoost — как пропуск")
    return pd.DataFrame(rows)


# =============================================================================
# 6. ПРИЗНАКИ ДЛЯ КАЖДОГО АЛГОРИТМА
# =============================================================================

def common_feature_info(train_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for i, c in enumerate(COMMON_FEATURES, 1):
        if c in NUMERIC_FEATURES:
            kind = "числовой"
        elif c in ERROR_FEATURES:
            kind = f"бинарный ({ENC_MULTI_HOT} из errors)"
        else:
            kind = f"категориальный, исходный вид ({train_df[c].nunique()} категорий в train)"
        rows.append({"position": i, "feature": c, "block": FEATURE_BLOCKS.get(c, ""), "type": kind,
                     "description": FEATURE_DESCRIPTIONS.get(c, "")})
    return pd.DataFrame(rows)


def build_model_features(train_df: pd.DataFrame, mcc_codes: dict) -> tuple[dict, dict, pd.DataFrame, pd.DataFrame]:
    """
    Обучает кодировщики всех алгоритмов на train и описывает итоговые признаки.
    Возвращает: {модель: ModelEncoder}, {модель: таблица признаков}, сводку по блокам,
    таблицу опорных категорий.
    """
    _log("\n[STEP 5] Итоговые наборы признаков для каждого алгоритма (кодирование по train)...")
    encoders, infos = {}, {}
    for m in MODELS:
        enc = ModelEncoder(m).fit(train_df)
        encoders[m] = enc
        infos[m] = enc.feature_info(mcc_codes)
        _log(f"  {MODEL_TITLES[m]:<20} {enc.n_features_out_:>4} признаков")

    # Сводка: число признаков по логическим блокам
    summary = pd.DataFrame(index=BLOCK_ORDER)
    for m in MODELS:
        summary[MODEL_TITLES[m]] = infos[m].groupby("block").size().reindex(BLOCK_ORDER).fillna(0).astype(int)
    summary.loc["Итого"] = summary.sum()
    summary = summary.rename_axis("block").reset_index()

    # Опорные категории Dummy Encoding (определены по train)
    ref_rows = []
    for c in CATEGORICAL_FEATURES:
        s = train_df[c]
        vc = s.value_counts()
        vc = vc[vc > 0]
        ref = encoders["lr"].dummy_.reference_[c]
        ref_rows.append({
            "feature": c, "categories_in_train": len(vc), "reference_category": ref,
            "reference_description": (mcc_codes.get(str(ref), "") if c == "mcc" else ""),
            "reference_rows_train": int(vc[ref]), "reference_share_pct": round(vc[ref] / len(s) * 100, 2),
            "used_by": "LR, Random Forest" if c != "mcc" else "LR",
        })
    refs = pd.DataFrame(ref_rows)
    return encoders, infos, summary, refs


def log_feature_summary(infos: dict, summary: pd.DataFrame, refs: pd.DataFrame) -> None:
    _log("\n" + "=" * 78)
    _log("  ПРИЗНАКИ ПО АЛГОРИТМАМ (число признаков по логическим блокам)")
    _log("=" * 78)
    _log(summary.to_string(index=False))
    _log("\n  Опорные категории Dummy Encoding (самая частая категория train):")
    for _, r in refs.iterrows():
        desc = f" ({r['reference_description']})" if r["reference_description"] else ""
        _log(f"    - {r['feature']}: {r['reference_category']}{desc} — {r['reference_share_pct']}% строк train")
    _log("\n  Исключены из датасета:")
    for col, reason in EXCLUDED_COLUMNS:
        _log(f"    - {col}: {reason}")
    _log("=" * 78)


# =============================================================================
# 7. СОХРАНЕНИЕ ДАТАСЕТА
# =============================================================================

PREVIEW_RANDOM_ROWS = 1000   # случайных строк из каждой выборки в файлах для просмотра
PREVIEW_FRAUD_ROWS = 300     # фродовых строк из каждой выборки (фрод встречается редко)
WRITE_CHUNK_ROWS = 500_000   # запись частями: меньше пиковое потребление памяти


def _default_dataset_dir() -> Path:
    """Папка датасета: PREPROCESSED_DATA_DIR из config, иначе рядом с DEFAULT_PREPROCESS_DATA,
    иначе внутри RESULT_DIR."""
    import config
    d = getattr(config, "PREPROCESSED_DATA_DIR", None)
    if d:
        return Path(d)
    p = getattr(config, "DEFAULT_PREPROCESS_DATA", None)
    if p:
        return Path(p).parent / "exp1_dataset"
    return Path(config.RESULT_DIR) / "exp1_dataset"


def _compact_numeric(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Числовые признаки: целочисленные (по train и test) -> int32, остальные -> float32."""
    for c in NUMERIC_FEATURES:
        both = pd.concat([train_df[c], test_df[c]], ignore_index=True)
        v = both.to_numpy(dtype=np.float64)
        is_int = np.all(np.isfinite(v)) and np.all(v == np.rint(v)) and np.abs(v).max() < 2 ** 31
        dt = np.int32 if is_int else np.float32
        train_df[c] = train_df[c].astype(dt)
        test_df[c] = test_df[c].astype(dt)


def _out_frame(part: pd.DataFrame, rows) -> pd.DataFrame:
    """Часть датасета для записи: date, is_fraud и 30 признаков."""
    sub = part.iloc[rows]
    out = sub[["_date_for_split", "is_fraud"] + COMMON_FEATURES].rename(columns={"_date_for_split": "date"})
    return out.reset_index(drop=True)


def _write_split(part: pd.DataFrame, base: Path, full_csv: bool) -> list:
    """Пишет выборку по частям. Основной формат — Parquet (типы, включая category, сохраняются);
    без pyarrow — CSV.GZ."""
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

    if full_csv:  # несколько ГБ; в Excel не откроется (лимит ~1 млн строк)
        path = base.with_suffix(".csv")
        for k, i in enumerate(range(0, n, WRITE_CHUNK_ROWS)):
            _out_frame(part, slice(i, i + WRITE_CHUNK_ROWS)).to_csv(
                path, mode="w" if k == 0 else "a", header=(k == 0), index=False)
        written.append(path)
    return written


def _preview_positions(y: np.ndarray, rng: np.random.Generator):
    """Позиции строк для просмотра: случайные + фродовые (фрод иначе почти не попадёт в выборку)."""
    rnd = rng.choice(len(y), size=min(PREVIEW_RANDOM_ROWS, len(y)), replace=False)
    fraud_idx = np.flatnonzero(y == 1)
    frd = rng.choice(fraud_idx, size=min(PREVIEW_FRAUD_ROWS, len(fraud_idx)), replace=False)
    pos = np.union1d(rnd, frd)  # отсортированы => порядок по времени
    kind = np.where(np.isin(pos, rnd), "random", "fraud")
    return pos, kind


def _split_summary(parts: dict) -> pd.DataFrame:
    rows = []
    for name, part in parts.items():
        y = part["is_fraud"].to_numpy()
        dates = part["_date_for_split"]
        by_month = part.groupby(dates.dt.to_period("M"))["is_fraud"].sum()
        rows.append({
            "split": name, "rows": len(y), "fraud": int(y.sum()),
            "fraud_rate_pct": round(float(y.mean()) * 100, 4),
            "date_from": str(dates.min().date()), "date_to": str(dates.max().date()),
            "months": len(by_month), "months_without_fraud": int((by_month == 0).sum()),
        })
    return pd.DataFrame(rows)


def save_dataset(out_dir, train_df: pd.DataFrame, test_df: pd.DataFrame, encoders: dict, infos: dict,
                 summary: pd.DataFrame, refs: pd.DataFrame, cat_check: pd.DataFrame,
                 full_csv: bool = False) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _log(f"\n[STEP 6] Сохранение датасета: {out}")
    t0 = time.time()

    written = []
    written += _write_split(train_df, out / "exp1_train", full_csv)
    written += _write_split(test_df, out / "exp1_test", full_csv)

    # --- признаки ---
    common_feature_info(train_df).to_csv(out / "exp1_features_common.csv", index=False, encoding="utf-8-sig")
    for m in MODELS:
        infos[m].to_csv(out / f"exp1_features_{m}.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out / "exp1_features_summary.csv", index=False, encoding="utf-8-sig")
    refs.to_csv(out / "exp1_reference_categories.csv", index=False, encoding="utf-8-sig")
    cat_check.to_csv(out / "exp1_categories_train_vs_test.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(EXCLUDED_COLUMNS, columns=["column", "reason"]).to_csv(
        out / "exp1_excluded_columns.csv", index=False, encoding="utf-8-sig")
    split = _split_summary({"train": train_df, "test": test_df})
    split.to_csv(out / "exp1_split_summary.csv", index=False, encoding="utf-8-sig")

    # --- просмотр: одни и те же строки в общем виде и после кодирования под каждую модель ---
    rng = np.random.default_rng(42)
    common_parts, model_parts = [], {m: [] for m in MODELS}
    for name, part in (("train", train_df), ("test", test_df)):
        pos, kind = _preview_positions(part["is_fraud"].to_numpy(), rng)
        meta = pd.DataFrame({"split": name, "row_in_split": pos, "sample_type": kind})
        rows = _out_frame(part, pos)
        common_parts.append(pd.concat([meta, rows], axis=1))
        feats = rows[COMMON_FEATURES]
        for m in MODELS:
            enc = encoders[m]
            Xm = enc.transform(feats)
            if not isinstance(Xm, pd.DataFrame):
                Xm = pd.DataFrame(Xm, columns=enc.feature_names_)
            model_parts[m].append(pd.concat([meta, rows[["date", "is_fraud"]], Xm.reset_index(drop=True)], axis=1))
    pd.concat(common_parts, ignore_index=True).to_csv(out / "exp1_preview_common.csv", index=False, encoding="utf-8-sig")
    for m in MODELS:
        pd.concat(model_parts[m], ignore_index=True).to_csv(
            out / f"exp1_preview_{m}.csv", index=False, encoding="utf-8-sig")

    _write_readme(out, summary, refs, split, [p.name for p in written])

    _log("  Файлы:")
    for p in sorted(out.iterdir()):
        _log(f"    {p.name:<36} {p.stat().st_size / 1e6:>10.1f} МБ")
    _log(f"  [время: {time.time() - t0:.0f} с]")


def _write_readme(out: Path, summary: pd.DataFrame, refs: pd.DataFrame, split: pd.DataFrame,
                  data_files: list) -> None:
    ref_lines = "\n".join(
        f"    {r['feature']}: {r['reference_category']}"
        + (f" ({r['reference_description']})" if r["reference_description"] else "")
        for _, r in refs.iterrows())
    text = f"""Общий датасет (стандартная предобработка, default_preprocess_data.py)
====================================================================

Одинаков для всех алгоритмов и экспериментов. Категориальные признаки здесь в
исходном виде; под каждый алгоритм они кодируются в model_encoders.py (шаг
пайплайна модели), как и масштабирование для LR.

Полный датасет:
  {", ".join(data_files)}
  Столбцы: date, is_fraud, затем {len(COMMON_FEATURES)} признаков:
    {len(NUMERIC_FEATURES)} числовых, {len(ERROR_FEATURES)} признаков errors ({ENC_MULTI_HOT}),
    {len(CATEGORICAL_FEATURES)} категориальных: {", ".join(CATEGORICAL_FEATURES)}.
  date и is_fraud признаками НЕ являются.
  Чтение:  default_preprocess_data.load_prepared_data(папка)
           (или pandas.read_parquet("exp1_train.parquet"), нужен pyarrow)

Итоговые признаки для каждого алгоритма (приложение В):
  exp1_features_lr.csv   Logistic Regression
  exp1_features_rf.csv   Random Forest
  exp1_features_xgb.csv  XGBoost
  Столбцы: position, model, feature, source_column, block, encoding, category_value, description.
  exp1_features_summary.csv — число признаков по логическим блокам:
{summary.to_string(index=False)}

Кодирование категориальных признаков:
  LR:            Dummy Encoding (One-Hot, k−1) для всех 6 категориальных признаков, включая mcc
  Random Forest: Dummy Encoding (One-Hot, k−1) для 5 малых признаков; mcc — Ordinal Encoding (значение кода)
  XGBoost:       Native Categorical Handling (тип category, enable_categorical=True)
  errors:        {ENC_MULTI_HOT} (7 признаков) — одинаково для всех
  Опорные категории Dummy Encoding (самые частые в train), exp1_reference_categories.csv:
{ref_lines}

Прочее:
  exp1_features_common.csv           30 признаков общего датасета
  exp1_categories_train_vs_test.csv  категории train и test, новые категории в test
  exp1_excluded_columns.csv          исключённые столбцы и причины
  exp1_split_summary.csv             размеры выборок, доля фрода, период, месяцы без фрода
  exp1_preview_common.csv            {PREVIEW_RANDOM_ROWS} случайных + до {PREVIEW_FRAUD_ROWS} фродовых строк из каждой
                                     выборки (доля фрода в файле выше реальной)
  exp1_preview_lr/_rf/_xgb.csv       те же строки после кодирования под каждый алгоритм

Разбиение по времени:
{split.to_string(index=False)}

Пропуски в числовых признаках (если есть) заполняются медианой train.
"""
    (out / "README.txt").write_text(text, encoding="utf-8")


# =============================================================================
# 8. ВЫСОКОУРОВНЕВЫЙ ИНТЕРФЕЙС
# =============================================================================

@dataclass
class PreparedData:
    train_df: pd.DataFrame       # 30 признаков общего датасета, строки по времени
    test_df: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    dates_train: np.ndarray      # datetime64, в том же порядке, что train_df
    dates_test: np.ndarray
    mcc_codes: dict = field(default_factory=dict)
    feature_names: list = field(default_factory=lambda: list(COMMON_FEATURES))


def prepare_data(test_cutoff_year: int = 2018, dataset_dir: str | None = None,
                 full_csv: bool = False) -> PreparedData:
    """
    Полный цикл: загрузка -> очистка -> разбиение -> пропуски -> признаки по алгоритмам
    -> сохранение (если указан dataset_dir).
    """
    from config import TRANSACTIONS_PATH, USERS_PATH, CARDS_PATH, MCC_PATH, LABELS_PATH

    t0 = time.time()
    df_raw, mcc_codes = load_and_merge(TRANSACTIONS_PATH, USERS_PATH, CARDS_PATH, MCC_PATH, LABELS_PATH)
    df = preprocess(df_raw)
    del df_raw
    train_df, test_df = time_split(df, test_cutoff_year)
    del df

    impute_numeric(train_df, test_df)
    _compact_numeric(train_df, test_df)
    cat_check = check_categories(train_df, test_df)

    encoders, infos, summary, refs = build_model_features(train_df, mcc_codes)
    log_feature_summary(infos, summary, refs)

    if dataset_dir:
        save_dataset(dataset_dir, train_df, test_df, encoders, infos, summary, refs, cat_check, full_csv=full_csv)

    data = PreparedData(
        train_df=train_df[COMMON_FEATURES], test_df=test_df[COMMON_FEATURES],
        y_train=train_df["is_fraud"].to_numpy(dtype=np.int8), y_test=test_df["is_fraud"].to_numpy(dtype=np.int8),
        dates_train=train_df["_date_for_split"].to_numpy(), dates_test=test_df["_date_for_split"].to_numpy(),
        mcc_codes=mcc_codes,
    )
    _log(f"\n[ГОТОВО] общая длительность: {time.time() - t0:.0f} с")
    return data


def load_prepared_data(dataset_dir: str) -> PreparedData:
    """Читает сохранённый общий датасет без повторной предобработки."""
    d = Path(dataset_dir)

    def read(split):
        if (d / f"exp1_{split}.parquet").exists():
            df = pd.read_parquet(d / f"exp1_{split}.parquet")
        else:  # CSV.GZ: типы category восстанавливаются вручную
            df = pd.read_csv(d / f"exp1_{split}.csv.gz", parse_dates=["date"])
            for c in CATEGORICAL_FEATURES:
                df[c] = df[c].astype("category")
        missing = [c for c in COMMON_FEATURES if c not in df.columns]
        if missing:
            raise KeyError(f"В {split} нет столбцов общего датасета: {missing} "
                           f"(датасет сохранён старой версией предобработки?)")
        return df

    tr, te = read("train"), read("test")
    mcc_codes = {}
    try:
        import config
        with open(config.MCC_PATH, "r", encoding="utf-8") as f:
            mcc_codes = json.load(f)
    except Exception:
        pass
    _log(f"[INFO] Датасет прочитан из {d}: train {tr.shape}, test {te.shape}")
    return PreparedData(
        train_df=tr[COMMON_FEATURES], test_df=te[COMMON_FEATURES],
        y_train=tr["is_fraud"].to_numpy(dtype=np.int8), y_test=te["is_fraud"].to_numpy(dtype=np.int8),
        dates_train=tr["date"].to_numpy(), dates_test=te["date"].to_numpy(), mcc_codes=mcc_codes,
    )


# =============================================================================
# ТОЧКА ВХОДА: предобработка без обучения, с сохранением датасета
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Стандартная предобработка и сохранение общего датасета")
    parser.add_argument("--out", default=None, help="папка для датасета (по умолчанию из config)")
    parser.add_argument("--full-csv", action="store_true",
                        help="дополнительно сохранить полный датасет в CSV (несколько ГБ)")
    args = parser.parse_args()
    data = prepare_data(dataset_dir=args.out or _default_dataset_dir(), full_csv=args.full_csv)
    _log(f"\ntrain: {data.train_df.shape}, test: {data.test_df.shape}")