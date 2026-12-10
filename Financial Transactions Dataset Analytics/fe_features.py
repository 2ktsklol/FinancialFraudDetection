"""
fe_features.py
==============
Инженерия признаков для эксперимента 2 (и эксперимента 4: FE + SMOTE).

Строит датасет dataset_v3_fe: те же строки train / test, что в общем датасете v3
(то же разбиение, те же исключённые месяцы без фрода), но с изменённым составом
признаков — 41 признак вместо 31.

ПРИНЦИПЫ
--------
1. Признаки истории клиента и карты используют ТОЛЬКО операции, совершённые раньше
   текущей (по дате; при одинаковом времени — по id). Текущая операция в расчёт
   не входит. Будущее не используется.
2. Метки класса в признаках не участвуют, поэтому признаки можно рассчитать один раз
   по всей хронологии (2010–2019) без утечки.
3. История строится по ВСЕМ операциям transactions_data.csv (13,3 млн), включая
   неразмеченные и операции месяцев, исключённых из обучения: банк видит весь поток
   операций клиента, а исключение месяцев связано только с качеством меток.

ПРИЗНАКИ
--------
А. Преобразования признаков операции
   amount_abs           модуль суммы (заменяет amount вместе с is_refund)
   is_refund            1, если сумма < 0 (возврат)
   amount_to_limit      модуль суммы / кредитный лимит карты (лимит 0 -> пропуск)
   hour                 час операции
   is_foreign_merchant  мерчант за пределами США (онлайн-операция -> 0)
Б. Величины на момент операции (вместо атрибутов «на дату выгрузки»)
   age_at_tx            возраст клиента на дату операции
   years_to_retirement  лет до пенсионного возраста на дату операции
   card_age_years       лет с открытия счёта карты (может быть < 0: дата открытия в
                        датасете бывает позже операции)
   years_to_expiry      лет до окончания срока действия карты
В. Поведение относительно собственной истории (только прошлые операции)
   card_tx_1h           операций по карте за предыдущий час
   card_tx_24h          операций по карте за предыдущие 24 часа
   log_secs_since_prev  log(1 + секунд с предыдущей операции по карте); первая — пропуск
   amount_vs_client_mean модуль суммы / средний модуль суммы прошлых операций клиента
   is_new_merchant      1 — клиент впервые платит этому мерчанту
   is_new_mcc           1 — клиент впервые совершает операцию в этой категории MCC
   is_new_state         1 — клиент впервые платит мерчанту в этом штате / стране
                        (онлайн-операция -> пропуск)
   client_online_share  доля онлайн-операций среди прошлых операций клиента
   card_errors_24h      операций с ошибками по карте за предыдущие 24 часа

Исключаются: amount (-> amount_abs + is_refund), user_current_age, user_birth_year,
user_birth_month (-> age_at_tx), user_retirement_age (-> years_to_retirement),
card_acct_open_year (-> card_age_years), card_expires_year (-> years_to_expiry),
user_per_capita_income.

Запуск:  python fe_features.py          (создать / пересоздать dataset_v3_fe)
Чтение:  load_fe_data()                 (создаёт датасет, если его ещё нет)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from default_preprocess_data import (
    DATASET_VERSION, _default_dataset_dir, _money_to_float, _part_stats, _split_summary, check_categories,
    dataset_exists, exclude_zero_fraud_months, impute_numeric, load_and_merge, load_prepared_data,
    preprocess, read_transactions, time_split, _compact_numeric,
)
from model_encoders import (
    CATEGORICAL_FEATURES, COMMON_FEATURES, ERROR_FEATURES, FEATURE_BLOCKS, FEATURE_DESCRIPTIONS,
)

FE_VERSION = f"{DATASET_VERSION}_fe"

US_STATES = set("""AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ
NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY AA AE AP""".split())  # AA/AE/AP — почта ВС США

HISTORY_FEATURES = ["card_tx_1h", "card_tx_24h", "log_secs_since_prev", "amount_vs_client_mean",
                    "is_new_merchant", "is_new_mcc", "is_new_state", "client_online_share", "card_errors_24h"]
TX_FEATURES = ["amount_abs", "is_refund", "amount_to_limit", "hour", "is_foreign_merchant"]
TIME_FEATURES = ["age_at_tx", "years_to_retirement", "card_age_years", "years_to_expiry"]
NEW_FEATURES = TX_FEATURES + TIME_FEATURES + HISTORY_FEATURES

REMOVED_FEATURES = ["amount", "user_current_age", "user_birth_year", "user_birth_month", "user_retirement_age",
                    "card_acct_open_year", "card_expires_year", "user_per_capita_income"]

FE_FEATURES = [c for c in COMMON_FEATURES if c not in REMOVED_FEATURES and c not in CATEGORICAL_FEATURES] \
    + NEW_FEATURES + CATEGORICAL_FEATURES

FE_INFO = {
    "amount_abs": ("Транзакция", "|amount|", "модуль суммы; вместе с is_refund заменяет amount — SHAP эксп. 1: "
                   "модель не отделяла возвраты от микросумм"),
    "is_refund": ("Транзакция", "amount < 0", "возврат (отрицательная сумма)"),
    "amount_to_limit": ("Транзакция", "|amount| / credit_limit", "относительная величина операции для карты"),
    "hour": ("Транзакция", "час из даты операции", "EDA: 9–13 ч — 53,6% фрода при 34,2% операций"),
    "is_foreign_merchant": ("Мерчант", "merchant_state не штат США (онлайн -> 0)",
                            "EDA train: 0,64% операций, 4,2% фрода, lift 6,5"),
    "age_at_tx": ("Клиент: демография", "год операции − год рождения (с учётом месяца)",
                  "возраст на момент операции вместо возраста на дату выгрузки"),
    "years_to_retirement": ("Клиент: демография", "retirement_age − age_at_tx", "то же для пенсионного возраста"),
    "card_age_years": ("Карта", "год операции − год открытия счёта", "срок жизни карты на момент операции"),
    "years_to_expiry": ("Карта", "год окончания срока − год операции", "срок до окончания действия карты"),
    "card_tx_1h": ("История", "число прошлых операций карты за 1 ч", "всплеск активности по карте"),
    "card_tx_24h": ("История", "число прошлых операций карты за 24 ч", "всплеск активности по карте"),
    "log_secs_since_prev": ("История", "log(1 + с. с предыдущей операции карты)", "частота операций по карте"),
    "amount_vs_client_mean": ("История", "|amount| / средний |amount| прошлых операций клиента",
                              "необычно крупная для клиента операция"),
    "is_new_merchant": ("История", "первая операция клиента у этого мерчанта", "новый для клиента продавец"),
    "is_new_mcc": ("История", "первая операция клиента в этой категории MCC", "новая для клиента категория"),
    "is_new_state": ("История", "первая операция клиента у мерчанта в этом штате / стране (онлайн -> пропуск)",
                     "необычное для клиента место"),
    "client_online_share": ("История", "доля онлайн-операций в прошлой истории клиента",
                            "онлайн-операция необычна для клиента, платящего лично"),
    "card_errors_24h": ("История", "число прошлых операций карты с ошибками за 24 ч",
                        "пробные операции по украденной карте"),
}

# Блоки и описания новых признаков — для таблиц важности и SHAP (словари общие с model_encoders)
FEATURE_BLOCKS.update({k: v[0] for k, v in FE_INFO.items()})
FEATURE_DESCRIPTIONS.update({k: f"{v[1]} — {v[2]}" for k, v in FE_INFO.items()})

_BIG = np.int64(10 ** 10)   # больше любого числа секунд в датасете: разделяет карты в составном ключе


def _log(msg: str = "") -> None:
    print(msg, flush=True)


# =============================================================================
# 1. ПРИЗНАКИ ИСТОРИИ (по всем операциям, только прошлые)
# =============================================================================

def _window_counts(group_code: np.ndarray, t: np.ndarray, order: np.ndarray, windows, flags=None) -> dict:
    """
    В порядке order (группа, время, id) для каждой операции считает число предыдущих
    операций той же группы со временем > t − w (и сумму flags по ним). Векторно:
    составной ключ группа·BIG + время и бинарный поиск.
    """
    k = group_code[order].astype(np.int64) * _BIG + t[order]
    pos = np.arange(len(k))
    out = {}
    for name, w in windows.items():
        lower = np.searchsorted(k, k - w, side="right")
        out[name] = pos - lower
        if flags is not None:
            c = np.concatenate([[0], np.cumsum(flags[order], dtype=np.int64)])
            out[name + "_flags"] = c[pos] - c[lower]
    return out


def history_features(tx: pd.DataFrame) -> pd.DataFrame:
    """
    tx — все транзакции (id, date, client_id, card_id, amount, use_chip, merchant_id,
    merchant_state, mcc, errors). Возвращает DataFrame признаков истории с индексом id.
    """
    t0 = time.time()
    n = len(tx)
    ts = pd.to_datetime(tx["date"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    if ts.isna().any():
        ts = ts.fillna(pd.to_datetime(tx["date"], errors="coerce"))
    t = ((ts - pd.Timestamp("2000-01-01")).dt.total_seconds()).to_numpy(dtype=np.int64)
    ids = tx["id"].to_numpy(dtype=np.int64)
    amt_abs = np.abs(_money_to_float(tx["amount"]).to_numpy(dtype=np.float64))
    online = (tx["use_chip"].astype(str) == "Online Transaction").to_numpy()
    has_err = tx["errors"].notna().to_numpy()
    res = {}

    # --- Карта: частота операций, время с предыдущей, ошибки ---
    card = pd.factorize(tx["card_id"])[0]
    order = np.lexsort((ids, t, card))
    wc = _window_counts(card, t, order, {"card_tx_1h": 3600, "card_tx_24h": 86400}, flags=has_err)
    tt, cc = t[order], card[order]
    prev = np.full(n, np.nan)
    same = np.r_[False, cc[1:] == cc[:-1]]
    prev[same] = (tt[1:] - tt[:-1])[same[1:]]
    for name, vals in (("card_tx_1h", wc["card_tx_1h"]), ("card_tx_24h", wc["card_tx_24h"]),
                       ("card_errors_24h", wc["card_tx_24h_flags"]), ("log_secs_since_prev", np.log1p(prev))):
        a = np.empty(n, dtype=np.float32)
        a[order] = vals
        res[name] = a
    _log(f"  карта: частота операций, интервалы, ошибки [{time.time() - t0:.0f} с]")

    # --- Клиент: средняя сумма прошлых операций, доля онлайн ---
    cl = pd.factorize(tx["client_id"])[0]
    order = np.lexsort((ids, t, cl))
    c_sorted = cl[order]
    pos = np.arange(n)
    start = np.searchsorted(c_sorted, c_sorted, side="left")
    cnt_prev = pos - start
    ca = np.concatenate([[0.0], np.cumsum(amt_abs[order])])
    co = np.concatenate([[0], np.cumsum(online[order], dtype=np.int64)])
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_prev = (ca[pos] - ca[start]) / cnt_prev
        ratio = np.where((cnt_prev > 0) & (mean_prev > 0), amt_abs[order] / mean_prev, np.nan)
        share = np.where(cnt_prev > 0, (co[pos] - co[start]) / cnt_prev, np.nan)
    for name, vals in (("amount_vs_client_mean", ratio), ("client_online_share", share)):
        a = np.empty(n, dtype=np.float32)
        a[order] = vals
        res[name] = a
    _log(f"  клиент: средняя сумма, доля онлайн [{time.time() - t0:.0f} с]")

    # --- Новизна: мерчант, MCC, штат (первая операция клиента с этим значением) ---
    chron = np.lexsort((ids, t))
    base = pd.DataFrame({"cl": cl[chron], "m": tx["merchant_id"].to_numpy()[chron],
                         "mcc": tx["mcc"].to_numpy()[chron],
                         "st": tx["merchant_state"].astype("category").cat.codes.to_numpy()[chron]})  # -1 = онлайн
    for name, col in (("is_new_merchant", "m"), ("is_new_mcc", "mcc"), ("is_new_state", "st")):
        first = (base.groupby(["cl", col], sort=False).cumcount().to_numpy() == 0).astype(np.float32)
        a = np.empty(n, dtype=np.float32)
        a[chron] = first
        res[name] = a
    res["is_new_state"][tx["merchant_state"].isna().to_numpy()] = np.nan
    _log(f"  новизна мерчанта, категории, штата [{time.time() - t0:.0f} с]")

    return pd.DataFrame(res, index=pd.Index(ids, name="id"))


# =============================================================================
# 2. ПРЕОБРАЗОВАНИЯ НА РАЗМЕЧЕННЫХ ДАННЫХ
# =============================================================================

def add_row_features(part: pd.DataFrame) -> None:
    """Признаки групп А и Б (по строке, без истории). Изменяет part на месте."""
    d = part["_date_for_split"]
    year, month = d.dt.year.to_numpy(), d.dt.month.to_numpy()
    amt = part["amount"].to_numpy(dtype=np.float64)
    part["amount_abs"] = np.abs(amt).astype(np.float32)
    part["is_refund"] = (amt < 0).astype(np.float32)
    lim = part["card_credit_limit"].to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        part["amount_to_limit"] = np.where(lim > 0, np.abs(amt) / lim, np.nan).astype(np.float32)
    part["hour"] = d.dt.hour.astype(np.float32).to_numpy()
    st = part["merchant_state"].astype("object")
    part["is_foreign_merchant"] = (st.notna() & ~st.isin(US_STATES)).astype(np.float32).to_numpy()
    age = year - part["user_birth_year"].to_numpy() - (month < part["user_birth_month"].to_numpy())
    part["age_at_tx"] = age.astype(np.float32)
    part["years_to_retirement"] = (part["user_retirement_age"].to_numpy() - age).astype(np.float32)
    part["card_age_years"] = (year - part["card_acct_open_year"].to_numpy()).astype(np.float32)
    part["years_to_expiry"] = (part["card_expires_year"].to_numpy() - year).astype(np.float32)


# =============================================================================
# 3. ПОСТРОЕНИЕ И ЧТЕНИЕ ДАТАСЕТА
# =============================================================================

def fe_dataset_dir() -> Path:
    return _default_dataset_dir().parent / f"dataset_{FE_VERSION}"


def feature_table(train_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for i, c in enumerate(FE_FEATURES, 1):
        if c in FE_INFO:
            block, formula, why = FE_INFO[c]
            kind = "новый"
        else:
            block, formula, why, kind = FEATURE_BLOCKS.get(c, ""), "исходный", FEATURE_DESCRIPTIONS.get(c, ""), "исходный"
        s = train_df[c]
        rows.append({"position": i, "feature": c, "status": kind, "block": block, "formula": formula,
                     "rationale": why,
                     "missing_share_train": round(float(s.isna().mean()), 4),
                     "mean_train": (round(float(s.mean()), 4) if not isinstance(s.dtype, pd.CategoricalDtype)
                                    else "")})
    rows += [{"position": "", "feature": c, "status": "исключён", "block": FEATURE_BLOCKS.get(c, ""),
              "formula": "", "rationale": "заменён признаком на момент операции / исключён (FE)",
              "missing_share_train": "", "mean_train": ""} for c in REMOVED_FEATURES]
    return pd.DataFrame(rows)


def fraud_rate_table(train_df: pd.DataFrame) -> pd.DataFrame:
    """Уровень фрода по значениям бинарных признаков и по квантилям числовых новых признаков (train)."""
    y = train_df["is_fraud"].to_numpy()
    rows = []
    for c in NEW_FEATURES:
        s = train_df[c]
        if set(pd.unique(s.dropna())) <= {0.0, 1.0}:
            groups = s.fillna(-1)
            labels = {-1.0: "пропуск", 0.0: "0", 1.0: "1"}
        else:
            q = pd.qcut(s, 5, duplicates="drop")
            groups = q.astype(str).where(s.notna(), "пропуск")
            labels = None
        g = pd.DataFrame({"g": groups.to_numpy(), "y": y}).groupby("g", observed=True)["y"].agg(["size", "sum"])
        for k, r in g.iterrows():
            rows.append({"feature": c, "value": labels.get(k, k) if labels else k, "n": int(r["size"]),
                         "fraud": int(r["sum"]), "fraud_rate_pct": round(r["sum"] / r["size"] * 100, 4)})
    return pd.DataFrame(rows)


def build_fe_dataset(out_dir: Path | None = None, test_cutoff_year: int = 2018):
    from config import TRANSACTIONS_PATH, USERS_PATH, CARDS_PATH, MCC_PATH, LABELS_PATH

    out = Path(out_dir) if out_dir else fe_dataset_dir()
    t0 = time.time()
    _log("=" * 78)
    _log(f"  Инженерия признаков: датасет {FE_VERSION} -> {out}")
    _log("=" * 78)

    _log("[FE 1] Чтение всех транзакций (включая неразмеченные)...")
    tx_all = read_transactions(TRANSACTIONS_PATH, extra_cols=("merchant_id",))
    _log(f"  транзакций: {len(tx_all):,}")
    _log("[FE 2] Признаки истории (только прошлые операции)...")
    hist = history_features(tx_all)
    tx = tx_all.drop(columns=["merchant_id"])
    del tx_all

    _log("\n[FE 3] Стандартная предобработка (как в общем датасете)...")
    df, mcc_codes = load_and_merge(TRANSACTIONS_PATH, USERS_PATH, CARDS_PATH, MCC_PATH, LABELS_PATH, transactions=tx)
    del tx
    idx = df["id"].to_numpy(dtype=np.int64)
    h = hist.reindex(idx)
    for c in HISTORY_FEATURES:
        df[c] = h[c].to_numpy()
    del hist, h
    df = preprocess(df, extra=HISTORY_FEATURES)
    train_df, test_df = time_split(df, test_cutoff_year)
    del df
    raw_summary = _split_summary({"train (до исключения месяцев)": train_df})
    train_df, months, blocks = exclude_zero_fraud_months(train_df)
    impute_numeric(train_df, test_df)
    _compact_numeric(train_df, test_df)

    _log("\n[FE 4] Признаки операции и величины на момент операции...")
    for part in (train_df, test_df):
        add_row_features(part)
    cat_check = check_categories(train_df, test_df)

    _log("\n[FE 5] Сводка по новым признакам (train):")
    ftab = feature_table(train_df)
    for _, r in ftab[ftab["status"] == "новый"].iterrows():
        _log(f"    {r['feature']:<22} пропусков {r['missing_share_train']:.2%}  среднее {r['mean_train']}")
    rates = fraud_rate_table(train_df)

    out.mkdir(parents=True, exist_ok=True)
    _log(f"\n[FE 6] Сохранение: {out}")
    cols = ["_date_for_split", "is_fraud"] + FE_FEATURES
    for name, part in (("train", train_df), ("test", test_df)):
        frame = part[cols].rename(columns={"_date_for_split": "date"}).reset_index(drop=True)
        try:
            frame.to_parquet(out / f"{name}.parquet", index=False, compression="zstd")
        except ImportError:
            frame.to_csv(out / f"{name}.csv.gz", index=False, compression="gzip")
    ftab.to_csv(out / "features.csv", index=False, encoding="utf-8-sig")
    rates.to_csv(out / "new_features_fraud_rate_train.csv", index=False, encoding="utf-8-sig")
    cat_check.to_csv(out / "categories_train_vs_test.csv", index=False, encoding="utf-8-sig")
    m = months.copy()
    m["month"] = m["month"].astype(str)
    m.to_csv(out / "months_train.csv", index=False, encoding="utf-8-sig")
    split = pd.concat([raw_summary, _split_summary({"train": train_df, "test": test_df})], ignore_index=True)
    split.to_csv(out / "split_summary.csv", index=False, encoding="utf-8-sig")
    (out / "README.txt").write_text(
        f"Датасет {FE_VERSION}: общий датасет {DATASET_VERSION} + инженерия признаков (fe_features.py).\n"
        f"Строки train / test совпадают с {DATASET_VERSION}. Признаков: {len(FE_FEATURES)}.\n"
        f"Новые: {', '.join(NEW_FEATURES)}\nИсключены: {', '.join(REMOVED_FEATURES)}\n"
        f"Признаки истории рассчитаны по всем транзакциям (включая неразмеченные), только по прошлым операциям.\n"
        f"features.csv — состав признаков; new_features_fraud_rate_train.csv — уровень фрода по значениям "
        f"новых признаков на train.\n\n{split.to_string(index=False)}\n", encoding="utf-8")
    _log(f"  Train: {_part_stats(train_df)}")
    _log(f"  Test : {_part_stats(test_df)}")
    _log(f"  Признаков: {len(FE_FEATURES)} (новых {len(NEW_FEATURES)}, исключено {len(REMOVED_FEATURES)})")
    _log(f"[ГОТОВО] {time.time() - t0:.0f} с")


def load_fe_data(s=None, dataset_dir=None, rebuild: bool = False):
    """Загрузчик для experiment_core (ExperimentConfig.data_loader)."""
    d = Path(dataset_dir) if dataset_dir else fe_dataset_dir()
    if rebuild or not dataset_exists(d):
        build_fe_dataset(d, s.test_cutoff_year if s is not None else 2018)
    data = load_prepared_data(str(d), features=FE_FEATURES)
    data.dataset_dir = str(d)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Инженерия признаков: построение dataset_v3_fe")
    parser.add_argument("--out", default=None, help="папка датасета (по умолчанию dataset_v3_fe)")
    args = parser.parse_args()
    build_fe_dataset(Path(args.out) if args.out else None)