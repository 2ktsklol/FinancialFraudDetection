"""
model_encoders.py
=================
Описание признаков общего датасета и их подготовка для XGBoost.

Стандартная предобработка (default_preprocess_data.py) выдаёт ОДИН общий датасет
из 31 признака, одинаковый для всех экспериментов (базовый, FE, SMOTE, FE + SMOTE):
    17 числовых + 7 индикаторов errors (Multi-Hot) + 7 категориальных в исходном виде.

Категориальные признаки (use_chip, merchant_state, gender, card_brand, card_type,
has_chip, mcc)
подаются в XGBoost без преобразования в числа — Native Categorical Handling:
тип pandas category + XGBClassifier(enable_categorical=True, tree_method="hist").
    - признак с числом категорий < max_cat_to_onehot (по умолчанию 4) делится по
      схеме «одна категория против остальных»;
    - признак с большим числом категорий (card_brand — 4, mcc — 109,
      merchant_state — ~190: штаты США и другие страны) делится
      оптимальным разбиением множества категорий на две группы
      (не более max_cat_threshold категорий в группе).

XGBEncoder — первый шаг пайплайна модели. При fit он запоминает набор категорий
каждого признака (по обучающей части фолда или всему train), чтобы коды категорий
при обучении и предсказании совпадали. Категория, которой не было при fit,
становится пропуском (XGBoost обрабатывает пропуски сам).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# =============================================================================
# ОПИСАНИЕ ПРИЗНАКОВ ОБЩЕГО ДАТАСЕТА
# =============================================================================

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

CATEGORICAL_FEATURES = [
    "use_chip",           # Chip / Swipe / Online Transaction
    "merchant_state",     # штат США или страна мерчанта; пропуск — онлайн-операция
    "user_gender",        # Female / Male
    "card_card_brand",    # Amex / Discover / Mastercard / Visa
    "card_card_type",     # Credit / Debit / Debit (Prepaid)
    "card_has_chip",      # YES / NO
    "mcc",                # 109 кодов категорий мерчантов
]

COMMON_FEATURES = NUMERIC_FEATURES + ERROR_FEATURES + CATEGORICAL_FEATURES

# Логические блоки (для приложения)
FEATURE_BLOCKS = {
    "amount": "Транзакция",
    "use_chip": "Транзакция",
    "mcc": "Мерчант",
    "merchant_state": "Мерчант",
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
    "Транзакция", "Мерчант", "Ошибки при проведении операции",
    "Клиент: демография", "Клиент: местоположение", "Клиент: финансы", "Карта",
]

FEATURE_DESCRIPTIONS = {
    "amount": "Сумма транзакции, $ (отрицательная — возврат)",
    "use_chip": "Способ проведения операции (Chip / Swipe / Online Transaction)",
    "mcc": "Код категории мерчанта (MCC)",
    "merchant_state": "Штат США или страна мерчанта (пропуск — онлайн-операция)",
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

# Названия способов представления (как в тексте работы)
ENC_NUMERIC = "числовой, без преобразования"
ENC_MULTI_HOT = "Multi-Hot Encoding"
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
# ПОДГОТОВКА ВХОДА XGBOOST
# =============================================================================

class XGBEncoder(BaseEstimator, TransformerMixin):
    """
    Общий датасет (DataFrame) -> вход XGBoost (DataFrame):
        17 числовых (float32), 7 errors (int8), 7 категориальных (category
        с фиксированным при fit набором категорий).

    Работает с любым набором признаков (эксперименты с FE): состав фиксируется при fit;
    категориальными считаются признаки из CATEGORICAL_FEATURES и столбцы типа category,
    индикаторы errors приводятся к int8, остальные признаки — к float32 (пропуски сохраняются).
    """

    def __init__(self, verbose: bool = False):
        self.verbose = verbose

    def _check(self, X) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("XGBEncoder ожидает pandas.DataFrame с признаками")
        if hasattr(self, "feature_names_"):
            missing = [c for c in self.feature_names_ if c not in X.columns]
            if missing:
                raise KeyError(f"XGBEncoder: нет столбцов, которые были при обучении: {missing}")

    def fit(self, X: pd.DataFrame, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("XGBEncoder ожидает pandas.DataFrame с признаками")
        self.feature_names_ = list(X.columns)
        self.categorical_ = [c for c in X.columns
                             if c in CATEGORICAL_FEATURES or isinstance(X[c].dtype, pd.CategoricalDtype)]
        self.categories_ = {c: _sorted_values(_present_values(X[c]).index) for c in self.categorical_}
        self.n_features_out_ = len(self.feature_names_)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check(X)
        cols, unseen = {}, {}
        for c in self.feature_names_:
            if c in self.categories_:
                cat = pd.Categorical(X[c], categories=self.categories_[c])
                n_new = int((pd.isna(cat) & X[c].notna().to_numpy()).sum())
                if n_new:
                    unseen[c] = n_new
                cols[c] = cat
            elif c in ERROR_FEATURES:
                cols[c] = X[c].to_numpy(dtype=np.int8)
            else:
                cols[c] = X[c].to_numpy(dtype=np.float32)
        if unseen and self.verbose:
            _log(f"  [ВНИМАНИЕ] категории, которых не было при обучении (станут пропуском): {unseen}")
        return pd.DataFrame(cols, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_, dtype=object)

    def feature_info(self) -> pd.DataFrame:
        """Таблица признаков на входе XGBoost (для приложения)."""
        rows = []
        for i, c in enumerate(self.feature_names_, 1):
            if c in self.categories_:
                enc = f"{ENC_NATIVE}; категорий: {len(self.categories_[c])}"
                src = c
            elif c in ERROR_FEATURES:
                enc, src = ENC_MULTI_HOT, "errors"
            else:
                enc, src = ENC_NUMERIC, c
            rows.append({"position": i, "feature": c, "source_column": src,
                         "block": FEATURE_BLOCKS.get(c, ""), "representation": enc,
                         "description": FEATURE_DESCRIPTIONS.get(c, "")})
        return pd.DataFrame(rows)