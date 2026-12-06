"""
check_merchant_geo.py
=====================
Диагностика: насколько фрод связан с географией мерчанта (merchant_state, zip).
Эти столбцы были признаками в эксперименте 1 НИР, а в дипломе исключены из
стандартной предобработки. Скрипт ничего не обучает — только считает частоты.

Запуск:  python check_merchant_geo.py
Результат: вывод в консоль + merchant_geo_check.csv (в RESULT_DIR).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import LABELS_PATH, RESULT_DIR, TRANSACTIONS_PATH

TEST_CUTOFF_YEAR = 2018
US_STATES = set("""AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ
NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY""".split())


def main():
    print("Чтение транзакций и меток...")
    tx = pd.read_csv(TRANSACTIONS_PATH, usecols=["id", "date", "use_chip", "merchant_state", "zip"],
                     dtype={"merchant_state": "string", "use_chip": "category"})
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        lab = pd.Series(json.load(f)["target"])
    lab.index = lab.index.astype(np.int64)
    tx["is_fraud"] = tx["id"].map((lab.str.strip().str.lower() == "yes").astype(np.int8))
    tx = tx[tx["is_fraud"].notna()]
    tx["is_fraud"] = tx["is_fraud"].astype(np.int8)
    year = pd.to_datetime(tx["date"]).dt.year
    tx["part"] = np.where(year < TEST_CUTOFF_YEAR, "train", "test")

    st = tx["merchant_state"].str.strip()
    tx["geo"] = np.select(
        [st.isna(), st.isin(US_STATES)],
        ["нет штата (онлайн)", "США (штат)"],
        default="за пределами США")

    rows = []
    print("\nФрод по географии мерчанта:")
    for part in ("train", "test"):
        p = tx[tx["part"] == part]
        n_f = int(p["is_fraud"].sum())
        g = p.groupby("geo", observed=True)["is_fraud"].agg(n="size", fraud="sum")
        g["share_tx_pct"] = g["n"] / len(p) * 100
        g["share_fraud_pct"] = g["fraud"] / n_f * 100
        g["fraud_rate_pct"] = g["fraud"] / g["n"] * 100
        g["lift"] = g["fraud_rate_pct"] / (n_f / len(p) * 100)
        print(f"\n  {part}: {len(p):,} транзакций, фрод {n_f:,}")
        print(g.round(3).to_string())
        rows.append(g.assign(part=part).reset_index())

    print("\nТоп-15 значений merchant_state по числу фрода (за пределами США):")
    for part in ("train", "test"):
        p = tx[(tx["part"] == part) & (tx["geo"] == "за пределами США")]
        top = p.groupby("merchant_state", observed=True)["is_fraud"].agg(n="size", fraud="sum")
        top["fraud_rate_pct"] = top["fraud"] / top["n"] * 100
        print(f"\n  {part}: значений {len(top)}")
        print(top.sort_values("fraud", ascending=False).head(15).round(2).to_string())

    Path(RESULT_DIR).mkdir(parents=True, exist_ok=True)
    out = Path(RESULT_DIR) / "merchant_geo_check.csv"
    pd.concat(rows, ignore_index=True).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\nСохранено: {out}")

    # --- Помесячно: где происходит фрод (онлайн / Италия / другие страны / США) ---
    seg = np.where(st.eq("Italy").fillna(False), "Италия", tx["geo"])
    tx["segment"] = pd.Series(seg, index=tx.index).replace({"за пределами США": "другие страны"})
    tx["month"] = pd.to_datetime(tx["date"]).dt.to_period("M").astype(str)
    monthly = (tx[tx["is_fraud"] == 1].pivot_table(index="month", columns="segment", values="is_fraud",
                                                   aggfunc="sum", fill_value=0))
    monthly = monthly.reindex(sorted(tx["month"].unique()), fill_value=0)
    for c in ("нет штата (онлайн)", "Италия", "другие страны", "США (штат)"):
        if c not in monthly.columns:
            monthly[c] = 0
    monthly = monthly[["нет штата (онлайн)", "Италия", "другие страны", "США (штат)"]]
    monthly["всего"] = monthly.sum(axis=1)
    ita_tx = tx[st.eq("Italy").fillna(False).to_numpy()].groupby("month").size()
    monthly["транзакций в Италии"] = ita_tx.reindex(monthly.index, fill_value=0)
    out_m = Path(RESULT_DIR) / "merchant_geo_monthly.csv"
    monthly.reset_index().to_csv(out_m, index=False, encoding="utf-8-sig")

    print("\nФрод по месяцам (2017-01 и далее):")
    print(monthly[monthly.index >= "2017-01"].to_string())
    first_ita = monthly.index[monthly["Италия"] > 0]
    if len(first_ita):
        print(f"\nПервый месяц с фродом в Италии: {first_ita[0]}; "
              f"итальянский фрод в train: {int(monthly.loc[monthly.index < str(TEST_CUTOFF_YEAR), 'Италия'].sum()):,}, "
              f"в test: {int(monthly.loc[monthly.index >= str(TEST_CUTOFF_YEAR), 'Италия'].sum()):,}")
    print(f"Сохранено: {out_m}")


if __name__ == "__main__":
    main()