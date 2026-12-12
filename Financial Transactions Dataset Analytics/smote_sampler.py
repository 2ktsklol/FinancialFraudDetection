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

5. Пропуски в числовых признаках (эксперимент 4: признаки истории, amount_to_limit).
   SMOTE-NC не работает с NaN, а XGBoost обрабатывает их сам, поэтому реальные операции
   сохраняют пропуски как есть. На время SMOTE-NC пропуски заполняются медианой окна,
   а набор пропущенных признаков операции («маска пропусков», например «нет истории
   клиента») становится ещё одним категориальным признаком — как комбинация ошибок.
   Синтетическая операция получает маску, наиболее частую среди соседей, и в отмеченных
   признаках снова получает NaN. Для эксперимента 3 (пропусков нет) ничего не меняется.
6. Бинарные признаки (binary_features: is_refund, is_new_merchant, ...) считаются
   категориальными (значения 0 / 1 / пропуск), т. е. берутся как мода среди соседей,
   а не интерполируются.
7. derived="fe" — пересчёт признаков, которые однозначно определяются другими признаками
   той же синтетической операции (только для синтетических строк):
     is_foreign_merchant = мерчант не в штате США (по синтетическому merchant_state);
     is_new_state        = пропуск, если операция онлайн (merchant_state — пропуск);
                           если операция не онлайн, а значение пропущено — самое частое
                           значение у реального фрода с известным штатом;
     amount_to_limit     = amount_abs / card_credit_limit (лимит 0 -> пропуск).
   Остальные признаки истории (card_tx_24h и т. п.) по синтетической операции восстановить
   нельзя: у неё нет настоящей истории — они интерполируются, как прочие числовые.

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

# Бинарные признаки инженерии (эксперимент 4) — для SMOTE-NC считаются категориальными
FE_BINARY_FEATURES = ("is_refund", "is_foreign_merchant", "is_new_merchant", "is_new_mcc", "is_new_state")


def _n_changed(old: np.ndarray, new: np.ndarray, rtol: float = 0.0) -> int:
    old, new = np.asarray(old, dtype=np.float64), np.asarray(new, dtype=np.float64)
    both_nan = np.isnan(old) & np.isnan(new)
    with np.errstate(invalid="ignore"):
        same = np.abs(old - new) <= rtol * np.abs(new)
    return int(np.sum(~(same | both_nan)))


class TabularSMOTE(BaseEstimator):
    history: list = []      # диагностика каждого вызова (для smote_screening.py)
    _cache: dict = {}       # ключ окна -> (X_res, y_res)
    cache_max: int = 16     # 15 окон + финальное обучение

    def __init__(self, sampling_strategy: float = 0.1, k_neighbors: int = 5, random_state: int = 42,
                 verbose: bool = False, cache: bool = True, binary_features: tuple = (), derived: str | None = None):
        self.sampling_strategy = sampling_strategy
        self.k_neighbors = k_neighbors
        self.random_state = random_state
        self.verbose = verbose
        self.cache = cache
        self.binary_features = binary_features
        self.derived = derived

    def _key(self, X: pd.DataFrame, y: np.ndarray):
        idx = X.index.to_numpy()
        return (len(X), int(y.sum()), tuple(idx[:3]), tuple(idx[-3:]), tuple(X.columns),
                float(self.sampling_strategy), int(self.k_neighbors), self.random_state,
                tuple(self.binary_features), self.derived)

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
        bin_cols = [c for c in self.binary_features if c in cols and c not in cat_cols and c not in err_cols]
        num_cols = [c for c in cols if c not in cat_cols and c not in err_cols and c not in bin_cols]
        n0, n_min = len(X), int((y == 1).sum())
        fraud = y == 1

        # --- Числовые: пропуски -> медиана (временно), стандартизация ---
        num_raw = X[num_cols].to_numpy(dtype=np.float64)
        nan_mask = np.isnan(num_raw)
        nan_idx = np.flatnonzero(nan_mask.any(axis=0))
        nan_cols = [num_cols[j] for j in nan_idx]
        if len(nan_idx) > 30:
            raise ValueError(f"Слишком много признаков с пропусками для маски: {len(nan_idx)}")
        num = num_raw.copy()
        for j in nan_idx:
            ok = ~nan_mask[:, j]
            num[~ok, j] = np.median(num_raw[ok, j]) if ok.any() else 0.0
        mu, sd = num.mean(axis=0), num.std(axis=0)
        sd[sd == 0] = 1.0
        int_like = np.zeros(len(num_cols), dtype=bool)
        if n_min:
            fr = num_raw[fraud]
            for j in range(len(num_cols)):
                v = fr[~np.isnan(fr[:, j]), j]
                int_like[j] = len(v) > 0 and bool(np.all(np.mod(v, 1) == 0))

        # --- Категориальные: коды, пропуск — отдельный код ---
        cat_levels = {c: X[c].cat.categories for c in cat_cols}
        missing_code = {c: len(cat_levels[c]) for c in cat_cols}
        cat = np.empty((n0, len(cat_cols)), dtype=np.float64)
        for j, c in enumerate(cat_cols):
            codes = X[c].cat.codes.to_numpy().astype(np.int64)
            codes[codes < 0] = missing_code[c]
            cat[:, j] = codes

        # --- Рабочая матрица: [числовые | категории | комбинация ошибок | бинарные | маска пропусков] ---
        parts = [(num - mu) / sd, cat]
        o_err = o_bin = o_nan = None
        width = len(num_cols) + len(cat_cols)
        if err_cols:
            bits = X[err_cols].to_numpy(dtype=np.int64)
            combo = bits @ (1 << np.arange(len(err_cols)))
            parts.append(combo[:, None].astype(np.float64))
            o_err, width = width, width + 1
        if bin_cols:
            bcodes = np.empty((n0, len(bin_cols)), dtype=np.float64)
            for j, c in enumerate(bin_cols):
                v = X[c].to_numpy(dtype=np.float64)
                bad = ~np.isnan(v) & ~np.isin(v, (0.0, 1.0))
                if bad.any():
                    raise ValueError(f"Бинарный признак {c} содержит значения кроме 0, 1 и пропуска")
                bcodes[:, j] = np.where(np.isnan(v), 2.0, v)
            parts.append(bcodes)
            o_bin, width = width, width + len(bin_cols)
        if nan_cols:
            nan_combo = nan_mask[:, nan_idx].astype(np.int64) @ (1 << np.arange(len(nan_idx)))
            parts.append(nan_combo[:, None].astype(np.float64))
            o_nan, width = width, width + 1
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

        # --- Обратно в исходные шкалы и типы (реальные строки — без изменений, с пропусками) ---
        syn_num = syn[:, :len(num_cols)] * sd + mu
        syn_num[:, int_like] = np.rint(syn_num[:, int_like])
        self.missing_share_ = {}
        if nan_cols:
            syn_nan = np.rint(syn[:, o_nan]).astype(np.int64)
            for t, j in enumerate(nan_idx):
                gone = ((syn_nan >> t) & 1) == 1
                syn_num[gone, j] = np.nan
                self.missing_share_[num_cols[j]] = {
                    "real_fraud": float(nan_mask[fraud, j].mean()) if n_min else 0.0,
                    "synthetic": float(gone.mean()) if n_syn else 0.0}
        syn_cat = np.rint(syn[:, len(num_cols):len(num_cols) + len(cat_cols)]).astype(np.int64)
        out = {}
        for j, c in enumerate(num_cols):
            out[c] = np.concatenate([num_raw[:, j], syn_num[:, j]]).astype(np.float32)
        self.unseen_share_ = {}
        for j, c in enumerate(cat_cols):
            seen = np.unique(cat[y == 1, j])
            self.unseen_share_[c] = float(np.mean(~np.isin(syn_cat[:, j], seen))) if n_syn else 0.0
            codes = np.concatenate([cat[:, j].astype(np.int64), syn_cat[:, j]])
            codes[codes == missing_code[c]] = -1
            out[c] = pd.Categorical.from_codes(codes, categories=cat_levels[c])
        if err_cols:
            syn_combo = np.rint(syn[:, o_err]).astype(np.int64)
            for j, c in enumerate(err_cols):
                out[c] = np.concatenate([bits[:, j], (syn_combo >> j) & 1]).astype(np.int8)
            self.share_with_errors_ = {"real_fraud": float(np.mean(combo[y == 1] > 0)) if n_min else 0.0,
                                       "synthetic": float(np.mean(syn_combo > 0)) if n_syn else 0.0}
        for j, c in enumerate(bin_cols):
            sc = np.rint(syn[:, o_bin + j])
            sv = np.where(sc == 2, np.nan, sc)
            out[c] = np.concatenate([X[c].to_numpy(dtype=np.float64), sv]).astype(X[c].dtype)
            if (bcodes[:, j] == 2).any():
                self.missing_share_[c] = {"real_fraud": float(np.mean(bcodes[fraud, j] == 2)) if n_min else 0.0,
                                          "synthetic": float(np.mean(sc == 2)) if n_syn else 0.0}
        self.derived_fixes_ = self._derive(out, n0, fraud) if (self.derived and n_syn) else {}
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
                                        if err_cols else {}),
                                     **{f"missing_{c}_{k}": v for c, d in self.missing_share_.items() for k, v in d.items()},
                                     **{f"fixed_{c}": v for c, v in self.derived_fixes_.items()}})
        if self.verbose:
            msg = (f"      SMOTE-NC: реальных {n0:,} (фрод {n_min:,}) + синтетических {n_syn:,} "
                   f"[{self.seconds_:.0f} с]")
            if err_cols:
                msg += (f"; доля с ошибками: реальный фрод {self.share_with_errors_['real_fraud']:.2%}, "
                        f"синтетика {self.share_with_errors_['synthetic']:.2%}")
            if self.missing_share_:
                msg += "; пропуски (реальный фрод / синтетика): " + ", ".join(
                    f"{c} {d['real_fraud']:.1%}/{d['synthetic']:.1%}" for c, d in self.missing_share_.items())
            if self.derived_fixes_:
                msg += "; пересчитано у синтетики: " + ", ".join(f"{c} {v:,}" for c, v in self.derived_fixes_.items())
            print(msg, flush=True)
        return X_res, y_res

    @staticmethod
    def _derive(out: dict, n0: int, fraud: np.ndarray) -> dict:
        """derived="fe": пересчёт производных признаков у синтетических строк (см. п. 7 описания)."""
        fixes = {}
        if "merchant_state" in out:
            from fe_features import US_STATES
            ms = np.asarray(out["merchant_state"], dtype=object)
            ms_missing = pd.isna(ms)
            syn_missing = ms_missing[n0:]
            if "is_foreign_merchant" in out:
                new = (~syn_missing & ~np.isin(ms[n0:], sorted(US_STATES))).astype(np.float32)
                fixes["is_foreign_merchant"] = _n_changed(out["is_foreign_merchant"][n0:], new)
                out["is_foreign_merchant"][n0:] = new
            if "is_new_state" in out:
                a = out["is_new_state"]
                old = a[n0:].astype(np.float64)
                new = old.copy()
                new[syn_missing] = np.nan
                need = ~syn_missing & np.isnan(new)
                if need.any():
                    real = a[:n0][fraud & ~ms_missing[:n0]].astype(np.float64)
                    real = real[~np.isnan(real)]
                    new[need] = float(real.mean() >= 0.5) if len(real) else 0.0
                fixes["is_new_state"] = _n_changed(old, new)
                a[n0:] = new.astype(a.dtype)
        if "amount_to_limit" in out and "amount_abs" in out and "card_credit_limit" in out:
            amt = out["amount_abs"][n0:].astype(np.float64)
            lim = out["card_credit_limit"][n0:].astype(np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                new = np.where(lim > 0, amt / lim, np.nan)
            fixes["amount_to_limit"] = _n_changed(out["amount_to_limit"][n0:], new, rtol=0.01)
            out["amount_to_limit"][n0:] = new.astype(np.float32)
        return fixes


def make_sampler(ratio: float, k_neighbors: int = 5, random_state: int = 42, verbose=False, cache=True,
                 binary_features: tuple = (), derived: str | None = None):
    return ("smote", TabularSMOTE(sampling_strategy=ratio, k_neighbors=k_neighbors, random_state=random_state,
                                  verbose=verbose, cache=cache, binary_features=tuple(binary_features),
                                  derived=derived))