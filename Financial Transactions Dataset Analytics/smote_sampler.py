"""
smote_sampler.py
================
Балансировка классов для экспериментов 3 и 4: SMOTE-NC (imbalanced-learn) в виде шага
пайплайна imblearn, который работает с таблицей после XGBEncoder (категориальные признаки —
pandas category, индикаторы ошибок — int8, остальные — float32).

Синтетические операции добавляются ТОЛЬКО в обучающую часть (fit пайплайна);
при предсказании (валидация, test, SHAP) сэмплер не применяется.

SMOTE-NC (Chawla et al., 2002, разд. 6.1)
-----------------------------------------
Для мошеннической операции выбирается один из k ближайших мошеннических соседей;
числовые признаки синтетической операции — точка на отрезке между ними, категориальные —
наиболее частое значение среди k соседей. Расстояние между операциями: евклидово по
числовым признакам + штраф за несовпадение категорий (медиана ст. отклонений числовых
признаков), категориальные признаки кодирует сам SMOTE-NC.

Подготовка данных перед SMOTE-NC
--------------------------------
1. Категориальные признаки (mcc, merchant_state, use_chip, ...) передаются ОДНИМ столбцом
   каждый (код категории) и объявляются категориальными; one-hot заранее не делается.
   Пропуск merchant_state (онлайн-операция) — отдельное значение, после балансировки
   снова становится пропуском.
2. Семь индикаторов ошибок (err_*) — это не one-hot одного признака, а multi-hot: у одной
   операции может быть несколько ошибок. Для SMOTE-NC они объединяются в ОДИН категориальный
   признак «комбинация ошибок» (например, «Bad CVV + Insufficient Balance»), а после
   балансировки снова раскладываются на 7 индикаторов. Так синтетическая операция получает
   комбинацию ошибок, реально встречающуюся у соседей, а 7 связанных столбцов не дают
   семикратного вклада в расстояние.
3. Числовые признаки на время поиска соседей и интерполяции стандартизуются (среднее 0,
   ст. отклонение 1 по обучающей части окна), затем возвращаются в исходный масштаб.
   Без этого расстояние определялось бы признаками с самым большим разбросом (доход,
   задолженность), а сумма операции или координаты почти не влияли бы на выбор соседей.
   Интерполяция линейна, поэтому обратное преобразование точное.
4. Числовые признаки, принимающие на мошеннических операциях только целые значения
   (год смены PIN, число карт и т. п.), после интерполяции округляются.

sampling_strategy — отношение числа мошеннических операций к легитимным после
балансировки: 0.1 = 1:10, 1.0 = 1:1.

Кэш
---
Результат SMOTE-NC зависит только от обучающей части окна, пропорции, k и random_state,
но не от гиперпараметров XGBoost. Поэтому при подборе гиперпараметров (30 попыток × 15 окон)
сбалансированная выборка каждого окна строится один раз и затем берётся из кэша
(ключ — строки окна и параметры SMOTE-NC). Результат при этом не меняется.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from model_encoders import ERROR_FEATURES


class TabularSMOTE(BaseEstimator):
    history: list = []      # диагностика каждого вызова (для smote_screening.py)
    _cache: dict = {}       # ключ окна -> (X_res, y_res)
    cache_max: int = 16     # 15 окон + финальное обучение

    def __init__(self, sampling_strategy: float = 0.1, k_neighbors: int = 5, random_state: int = 42,
                 verbose: bool = False, cache: bool = True):
        self.sampling_strategy = sampling_strategy
        self.k_neighbors = k_neighbors
        self.random_state = random_state
        self.verbose = verbose
        self.cache = cache

    def _key(self, X: pd.DataFrame, y: np.ndarray):
        idx = X.index.to_numpy()
        return (len(X), int(y.sum()), tuple(idx[:3]), tuple(idx[-3:]), tuple(X.columns),
                float(self.sampling_strategy), int(self.k_neighbors), self.random_state)

    # imblearn распознаёт сэмплер по наличию fit_resample
    def fit(self, X, y=None):
        return self

    def fit_resample(self, X: pd.DataFrame, y):
        from imblearn.over_sampling import SMOTENC

        if not isinstance(X, pd.DataFrame):
            raise TypeError("TabularSMOTE ожидает pandas.DataFrame (выход XGBEncoder)")
        t0 = time.time()
        y = np.asarray(y)
        key = self._key(X, y) if self.cache else None
        if key is not None and key in TabularSMOTE._cache:
            X_res, y_res, info = TabularSMOTE._cache[key]
            self.n_real_, self.n_synthetic_ = info["n_real"], info["n_synthetic"]
            self.seconds_ = round(time.time() - t0, 1)
            return X_res, y_res
        cols = list(X.columns)
        cat_cols = [c for c in cols if isinstance(X[c].dtype, pd.CategoricalDtype)]
        err_cols = [c for c in cols if c in ERROR_FEATURES]
        num_cols = [c for c in cols if c not in cat_cols and c not in err_cols]
        if X[num_cols].isna().any().any():
            bad = [c for c in num_cols if X[c].isna().any()]
            raise ValueError(f"SMOTE-NC не работает с пропусками в числовых признаках: {bad}")
        n0, n_min = len(X), int((y == 1).sum())

        # --- Рабочая матрица: [числовые (стандартизованные) | коды категорий | комбинация ошибок] ---
        num = X[num_cols].to_numpy(dtype=np.float64)
        mu, sd = num.mean(axis=0), num.std(axis=0)
        sd[sd == 0] = 1.0
        int_like = np.all(np.equal(np.mod(num[y == 1], 1), 0), axis=0) if n_min else np.zeros(len(num_cols), bool)

        cat_levels = {c: X[c].cat.categories for c in cat_cols}
        missing_code = {c: len(cat_levels[c]) for c in cat_cols}
        cat = np.empty((n0, len(cat_cols)), dtype=np.float64)
        for j, c in enumerate(cat_cols):
            codes = X[c].cat.codes.to_numpy().astype(np.int64)
            codes[codes < 0] = missing_code[c]
            cat[:, j] = codes
        parts = [(num - mu) / sd, cat]
        if err_cols:
            bits = X[err_cols].to_numpy(dtype=np.int64)
            combo = bits @ (1 << np.arange(len(err_cols)))
            parts.append(combo[:, None].astype(np.float64))
        W = np.hstack(parts)
        cat_idx = list(range(len(num_cols), W.shape[1]))

        k = int(min(self.k_neighbors, max(n_min - 1, 1)))
        sm = SMOTENC(categorical_features=cat_idx, sampling_strategy=self.sampling_strategy,
                     k_neighbors=k, random_state=self.random_state)
        W_res, y_res = sm.fit_resample(W, y)
        W_res, y_res = np.asarray(W_res, dtype=np.float64), np.asarray(y_res)
        if len(y_res) < n0 or not np.array_equal(y_res[:n0], y) or not (y_res[n0:] == 1).all():
            raise RuntimeError("Неожиданный порядок строк после SMOTE-NC: исходные строки должны идти первыми")
        syn = W_res[n0:]
        n_syn = len(syn)

        # --- Обратно в исходные шкалы и типы ---
        syn_num = syn[:, :len(num_cols)] * sd + mu
        syn_num[:, int_like] = np.rint(syn_num[:, int_like])
        syn_cat = np.rint(syn[:, len(num_cols):len(num_cols) + len(cat_cols)]).astype(np.int64)
        out = {}
        for j, c in enumerate(num_cols):
            out[c] = np.concatenate([num[:, j], syn_num[:, j]]).astype(np.float32)
        self.unseen_share_ = {}
        for j, c in enumerate(cat_cols):
            seen = np.unique(cat[y == 1, j])
            self.unseen_share_[c] = float(np.mean(~np.isin(syn_cat[:, j], seen))) if n_syn else 0.0
            codes = np.concatenate([cat[:, j].astype(np.int64), syn_cat[:, j]])
            codes[codes == missing_code[c]] = -1
            out[c] = pd.Categorical.from_codes(codes, categories=cat_levels[c])
        if err_cols:
            syn_combo = np.rint(syn[:, -1]).astype(np.int64)
            for j, c in enumerate(err_cols):
                out[c] = np.concatenate([bits[:, j], (syn_combo >> j) & 1]).astype(np.int8)
            self.share_with_errors_ = {"real_fraud": float(np.mean(combo[y == 1] > 0)) if n_min else 0.0,
                                       "synthetic": float(np.mean(syn_combo > 0)) if n_syn else 0.0}
        X_res = pd.DataFrame(out)[cols]

        self.n_real_, self.n_synthetic_ = n0, n_syn
        self.seconds_ = round(time.time() - t0, 1)
        if key is not None:
            if len(TabularSMOTE._cache) >= TabularSMOTE.cache_max:
                TabularSMOTE._cache.pop(next(iter(TabularSMOTE._cache)))
            TabularSMOTE._cache[key] = (X_res, y_res, {"n_real": n0, "n_synthetic": n_syn})
        TabularSMOTE.history.append({"ratio": self.sampling_strategy, "n_real": n0, "n_fraud": n_min,
                                     "n_synthetic": n_syn, "seconds": self.seconds_,
                                     **{f"unseen_{c}": v for c, v in self.unseen_share_.items()},
                                     **({f"errors_{k}": v for k, v in self.share_with_errors_.items()}
                                        if err_cols else {})})
        if self.verbose:
            msg = (f"      SMOTE-NC: реальных {n0:,} (фрод {n_min:,}) + синтетических {n_syn:,} "
                   f"[{self.seconds_:.0f} с]")
            if err_cols:
                msg += (f"; доля с ошибками: реальный фрод {self.share_with_errors_['real_fraud']:.2%}, "
                        f"синтетика {self.share_with_errors_['synthetic']:.2%}")
            print(msg, flush=True)
        return X_res, y_res


def make_sampler(ratio: float, k_neighbors: int = 5, random_state: int = 42, verbose=False, cache=True):
    return ("smote", TabularSMOTE(sampling_strategy=ratio, k_neighbors=k_neighbors,
                                  random_state=random_state, verbose=verbose, cache=cache))