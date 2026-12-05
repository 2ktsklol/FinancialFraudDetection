"""
model_encoders.py
=================
Кодирование признаков общего датасета под каждый алгоритм.

Стандартная предобработка (default_preprocess_data.py) выдаёт ОДИН общий датасет
из 30 признаков, одинаковый для всех моделей и экспериментов:
    17 числовых  + 7 индикаторов errors (Multi-Hot)  + 6 категориальных в исходном виде.

Категориальные признаки кодируются по-разному в зависимости от алгоритма. Это
делается здесь, как шаг пайплайна модели (аналогично масштабированию для LR):

    признак                       LR                     Random Forest            XGBoost
    use_chip, gender, card_brand, Dummy Encoding         Dummy Encoding           Native Categorical
    card_type, has_chip           (One-Hot, k-1)         (One-Hot, k-1)           Handling
    mcc                           Dummy Encoding         Ordinal Encoding         Native Categorical
                                  (One-Hot, k-1)         (значение кода MCC)      Handling
    errors (7 индикаторов)        Multi-Hot Encoding — одинаково для всех моделей (уже в датасете)

Итог: LR — 141 признак, Random Forest — 34, XGBoost — 30.

Опорная (исключаемая) категория в Dummy Encoding — самая частая категория в
данных, на которых вызван fit (в обучении — обучающая часть фолда или весь train).
Категория, которой не было при fit, кодируется так же, как опорная (все нули);
для XGBoost — как пропуск. Если verbose=True, о таких строках выводится предупреждение.

Использование в пайплайне:
    from sklearn.pipeline import Pipeline
    enc = ModelEncoder("lr")
    Pipeline([("enc", enc), ("scale", <StandardScaler на первых N_NUMERIC столбцах>), ("clf", ...)])

Порядок столбцов на выходе для LR и RF: [числовые][errors][dummy-блоки][mcc для RF].
Числовые всегда идут первыми (N_NUMERIC столбцов), чтобы масштабировать только их.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# =============================================================================
# ОПИСАНИЕ ПРИЗНАКОВ ОБЩЕГО ДАТАСЕТА
# =============================================================================

# Числовые признаки (в выходной матрице LR / RF идут первыми)
NUMERIC_FEATURES = [
    "amount",                       # сумма транзакции (возвраты — отрицательные)
    "user_current_age",             # возраст клиента на момент выгрузки датасета
    "user_birth_year",
    "user_birth_month",
    "user_retirement_age",
    "user_latitude",                # координаты клиента (не мерчанта)
    "user_longitude",
    "user_per_capita_income",
    "user_yearly_income",
    "user_total_debt",
    "user_credit_score",
    "user_num_credit_cards",
    "card_num_cards_issued",
    "card_credit_limit",
    "card_year_pin_last_changed",
    "card_expires_year",            # год окончания срока действия карты
    "card_acct_open_year",          # год открытия счёта
]
N_NUMERIC = len(NUMERIC_FEATURES)

# errors -> Multi-Hot: 7 типов; в записи может быть несколько через запятую
ERROR_TYPES = [
    "Bad Card Number", "Bad CVV", "Bad Expiration", "Bad PIN",
    "Bad Zipcode", "Insufficient Balance", "Technical Glitch",
]
ERROR_FEATURES = ["err_" + t.replace(" ", "_") for t in ERROR_TYPES]

# Категориальные признаки в исходном виде
SMALL_CATEGORICAL = [
    "use_chip",           # Chip / Swipe / Online Transaction
    "user_gender",        # Female / Male
    "card_card_brand",    # Amex / Discover / Mastercard / Visa
    "card_card_type",     # Credit / Debit / Debit (Prepaid)
    "card_has_chip",      # YES / NO
]
CATEGORICAL_FEATURES = SMALL_CATEGORICAL + ["mcc"]   # mcc — 109 кодов

COMMON_FEATURES = NUMERIC_FEATURES + ERROR_FEATURES + CATEGORICAL_FEATURES

MODELS = ("lr", "rf", "xgb")
MODEL_TITLES = {"lr": "Logistic Regression", "rf": "Random Forest", "xgb": "XGBoost"}

# Логические блоки (для приложения В)
FEATURE_BLOCKS = {
    "amount": "Транзакция",
    "use_chip": "Транзакция",
    "mcc": "Категория мерчанта (MCC)",
    "user_current_age": "Клиент: демография",
    "user_birth_year": "Клиент: демография",
    "user_birth_month": "Клиент: демография",
    "user_retirement_age": "Клиент: демография",
    "user_gender": "Клиент: демография",
    "user_latitude": "Клиент: местоположение",
    "user_longitude": "Клиент: местоположение",
    "user_per_capita_income": "Клиент: финансы",
    "user_yearly_income": "Клиент: финансы",
    "user_total_debt": "Клиент: финансы",
    "user_credit_score": "Клиент: финансы",
    "user_num_credit_cards": "Клиент: финансы",
    "card_card_brand": "Карта",
    "card_card_type": "Карта",
    "card_has_chip": "Карта",
    "card_num_cards_issued": "Карта",
    "card_credit_limit": "Карта",
    "card_year_pin_last_changed": "Карта",
    "card_expires_year": "Карта",
    "card_acct_open_year": "Карта",
}
FEATURE_BLOCKS.update({f: "Ошибки при проведении операции" for f in ERROR_FEATURES})
BLOCK_ORDER = [
    "Транзакция", "Категория мерчанта (MCC)", "Ошибки при проведении операции",
    "Клиент: демография", "Клиент: местоположение", "Клиент: финансы", "Карта",
]

FEATURE_DESCRIPTIONS = {
    "amount": "Сумма транзакции, $ (отрицательная — возврат)",
    "use_chip": "Способ проведения операции (Chip / Swipe / Online Transaction)",
    "mcc": "Код категории мерчанта (MCC)",
    "user_current_age": "Возраст клиента на момент выгрузки датасета (2019–2020 гг.)",
    "user_birth_year": "Год рождения клиента",
    "user_birth_month": "Месяц рождения клиента",
    "user_retirement_age": "Пенсионный возраст клиента",
    "user_gender": "Пол клиента",
    "user_latitude": "Широта места проживания клиента",
    "user_longitude": "Долгота места проживания клиента",
    "user_per_capita_income": "Доход на душу населения (per capita income), $",
    "user_yearly_income": "Годовой доход клиента, $",
    "user_total_debt": "Общая задолженность клиента, $",
    "user_credit_score": "Кредитный рейтинг клиента",
    "user_num_credit_cards": "Количество карт клиента",
    "card_card_brand": "Платёжная система карты",
    "card_card_type": "Тип карты (Credit / Debit / Debit (Prepaid))",
    "card_has_chip": "Наличие чипа на карте",
    "card_num_cards_issued": "Количество выпущенных экземпляров карты",
    "card_credit_limit": "Кредитный лимит карты, $",
    "card_year_pin_last_changed": "Год последней смены PIN-кода",
    "card_expires_year": "Год окончания срока действия карты",
    "card_acct_open_year": "Год открытия счёта карты",
}
FEATURE_DESCRIPTIONS.update({f: f"Ошибка при проведении операции: {t}"
                             for f, t in zip(ERROR_FEATURES, ERROR_TYPES)})

# Названия способов кодирования (как в тексте работы)
ENC_NUMERIC_LR = "числовой; стандартизация (StandardScaler) в пайплайне LR"
ENC_NUMERIC = "числовой; без масштабирования"
ENC_MULTI_HOT = "Multi-Hot Encoding"
ENC_DUMMY = "Dummy Encoding (One-Hot, k−1)"
ENC_ORDINAL = "Ordinal Encoding (значение кода MCC)"
ENC_NATIVE = "Native Categorical Handling (тип category)"


def _log(msg: str = "") -> None:
    print(msg, flush=True)


def _present_values(s: pd.Series) -> pd.Series:
    """Частоты значений без пропусков и без «пустых» категорий типа category."""
    vc = s.value_counts(dropna=True)
    return vc[vc > 0]


def _sorted_values(values) -> list:
    """Сортировка значений категории (числа — по возрастанию, строки — по алфавиту)."""
    vals = list(values)
    try:
        return sorted(vals)
    except TypeError:
        return sorted(vals, key=str)


# =============================================================================
# DUMMY ENCODING (ONE-HOT, k-1)
# =============================================================================

class DummyEncoder(BaseEstimator, TransformerMixin):
    """
    One-Hot Encoding с исключением опорной категории (k - 1 столбец на признак).

    fit: запоминает категории и выбирает опорную — самую частую (при равенстве
    частот — первую по порядку сортировки). Столбцы на выходе: «признак=значение»
    для всех категорий, кроме опорной; категории отсортированы.
    transform: опорная категория и категории, которых не было при fit, — нули.
    """

    def __init__(self, columns=None, verbose: bool = False):
        self.columns = columns
        self.verbose = verbose

    def fit(self, X: pd.DataFrame, y=None):
        self.categories_, self.reference_, self.kept_, self.reference_count_ = {}, {}, {}, {}
        for c in self.columns:
            vc = _present_values(X[c])
            if len(vc) == 0:
                raise ValueError(f"DummyEncoder: у признака {c} нет значений")
            cats = _sorted_values(vc.index)
            top = vc.max()
            ref = [v for v in cats if vc[v] == top][0]
            self.categories_[c] = cats
            self.reference_[c] = ref
            self.reference_count_[c] = int(top)
            self.kept_[c] = [v for v in cats if v != ref]
        self.feature_names_ = [f"{c}={v}" for c in self.columns for v in self.kept_[c]]
        return self

    def n_output(self) -> int:
        return len(self.feature_names_)

    def fill(self, X: pd.DataFrame, out: np.ndarray, col0: int) -> dict:
        """Записывает dummy-столбцы в out начиная со столбца col0. Возвращает {признак: строк с новой категорией}."""
        unseen = {}
        col = col0
        for c in self.columns:
            kept = self.kept_[c]
            codes = pd.Categorical(X[c], categories=kept).codes
            ok = codes >= 0
            if ok.any():
                out[np.flatnonzero(ok), col + codes[ok].astype(np.int64)] = 1.0
            vals = X[c]
            known = vals.isin(self.categories_[c]) | vals.isna()
            n_new = int((~known).sum())
            if n_new:
                unseen[c] = n_new
            col += len(kept)
        return unseen

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        out = np.zeros((len(X), self.n_output()), dtype=np.float32)
        unseen = self.fill(X, out, 0)
        if unseen and self.verbose:
            _log(f"  [ВНИМАНИЕ] категории, которых не было при fit (закодированы как опорная): {unseen}")
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_, dtype=object)


# =============================================================================
# КОДИРОВАНИЕ ПОД МОДЕЛЬ
# =============================================================================

class ModelEncoder(BaseEstimator, TransformerMixin):
    """
    Превращает общий датасет (30 признаков) во вход конкретной модели.

    model="lr":  [17 числовых][7 errors][Dummy k-1 по 6 категориальным, включая mcc]  -> 141, float32
    model="rf":  [17 числовых][7 errors][Dummy k-1 по 5 малым][mcc как код]          -> 34,  float32
    model="xgb": DataFrame: 17 числовых, 7 errors, 6 категориальных типа category    -> 30
                 (обучать с XGBClassifier(enable_categorical=True, tree_method="hist"))

    Для XGBoost набор категорий фиксируется при fit, чтобы на обучении и
    предсказании коды категорий совпадали; новая категория становится пропуском.
    """

    def __init__(self, model: str = "lr", verbose: bool = False):
        self.model = model
        self.verbose = verbose

    # --- служебное ---
    def _check(self, X: pd.DataFrame) -> None:
        if self.model not in MODELS:
            raise ValueError(f"model должен быть одним из {MODELS}, получено: {self.model!r}")
        if not isinstance(X, pd.DataFrame):
            raise TypeError("ModelEncoder ожидает pandas.DataFrame с признаками общего датасета")
        missing = [c for c in COMMON_FEATURES if c not in X.columns]
        if missing:
            raise KeyError(f"ModelEncoder: нет столбцов общего датасета: {missing}")

    # --- fit / transform ---
    def fit(self, X: pd.DataFrame, y=None):
        self._check(X)
        self.n_numeric_ = N_NUMERIC
        if self.model == "xgb":
            self.dummy_ = None
            self.categories_ = {c: _sorted_values(_present_values(X[c]).index) for c in CATEGORICAL_FEATURES}
            self.feature_names_ = list(COMMON_FEATURES)
        else:
            cols = CATEGORICAL_FEATURES if self.model == "lr" else SMALL_CATEGORICAL
            self.dummy_ = DummyEncoder(cols).fit(X)
            self.feature_names_ = NUMERIC_FEATURES + ERROR_FEATURES + self.dummy_.feature_names_
            if self.model == "rf":
                self.feature_names_ = self.feature_names_ + ["mcc"]
        self.n_features_out_ = len(self.feature_names_)
        return self

    def transform(self, X: pd.DataFrame):
        self._check(X)
        num = X[NUMERIC_FEATURES]
        if self.model == "xgb":
            out = pd.DataFrame(index=X.index)
            for c in NUMERIC_FEATURES:
                out[c] = num[c].astype(np.float32)
            for c in ERROR_FEATURES:
                out[c] = X[c].astype(np.int8)
            unseen = {}
            for c in CATEGORICAL_FEATURES:
                cat = pd.Categorical(X[c], categories=self.categories_[c])
                n_new = int((pd.isna(cat) & X[c].notna().to_numpy()).sum())
                if n_new:
                    unseen[c] = n_new
                out[c] = cat
            if unseen and self.verbose:
                _log(f"  [ВНИМАНИЕ] XGBoost: категории, которых не было при fit (станут пропуском): {unseen}")
            return out

        if num.isna().any().any() and self.model == "lr":
            bad = num.columns[num.isna().any()].tolist()
            raise ValueError(f"Пропуски в числовых признаках {bad}: LR их не принимает "
                             f"(заполнение выполняется в стандартной предобработке)")
        out = np.zeros((len(X), self.n_features_out_), dtype=np.float32)
        out[:, :N_NUMERIC] = num.to_numpy(dtype=np.float32)
        col = N_NUMERIC
        out[:, col:col + len(ERROR_FEATURES)] = X[ERROR_FEATURES].to_numpy(dtype=np.float32)
        col += len(ERROR_FEATURES)
        unseen = self.dummy_.fill(X, out, col)
        col += self.dummy_.n_output()
        if self.model == "rf":
            out[:, col] = X["mcc"].to_numpy(dtype=np.float32)
        if unseen and self.verbose:
            _log(f"  [ВНИМАНИЕ] {MODEL_TITLES[self.model]}: категории, которых не было при fit "
                 f"(закодированы как опорная): {unseen}")
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_, dtype=object)

    # --- описание признаков (для приложения В) ---
    def reference_categories(self) -> dict:
        return {} if self.dummy_ is None else dict(self.dummy_.reference_)

    def feature_info(self, mcc_descriptions: dict | None = None) -> pd.DataFrame:
        """Таблица признаков, которые получает модель: позиция, название, исходный столбец,
        логический блок, способ кодирования, значение категории, описание."""
        mcc_descriptions = mcc_descriptions or {}
        rows = []

        def add(feature, source, encoding, value="", description=None):
            if description is None:
                description = FEATURE_DESCRIPTIONS.get(source, "")
            rows.append({"feature": feature, "source_column": source,
                         "block": FEATURE_BLOCKS.get(source, FEATURE_BLOCKS.get(feature, "")),
                         "encoding": encoding, "category_value": value, "description": description})

        for c in NUMERIC_FEATURES:
            add(c, c, ENC_NUMERIC_LR if self.model == "lr" else ENC_NUMERIC)
        for c, t in zip(ERROR_FEATURES, ERROR_TYPES):
            rows.append({"feature": c, "source_column": "errors", "block": FEATURE_BLOCKS[c],
                         "encoding": ENC_MULTI_HOT, "category_value": t, "description": FEATURE_DESCRIPTIONS[c]})
        if self.model == "xgb":
            for c in CATEGORICAL_FEATURES:
                add(c, c, f"{ENC_NATIVE}; категорий: {len(self.categories_[c])}")
        else:
            for c in self.dummy_.columns:
                ref = self.dummy_.reference_[c]
                for v in self.dummy_.kept_[c]:
                    desc = FEATURE_DESCRIPTIONS.get(c, "")
                    if c == "mcc":
                        desc = f"MCC {v}: {mcc_descriptions.get(str(v), '')}".rstrip(": ")
                    add(f"{c}={v}", c, f"{ENC_DUMMY}; опорная категория: {ref}", str(v), desc)
            if self.model == "rf":
                add("mcc", "mcc", ENC_ORDINAL)
        info = pd.DataFrame(rows)
        info.insert(0, "position", np.arange(1, len(info) + 1))
        info.insert(1, "model", MODEL_TITLES[self.model])
        return info