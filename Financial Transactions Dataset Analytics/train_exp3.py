"""
train_exp3.py
=============
Эксперимент 3: XGBoost без инженерии признаков, с балансировкой классов SMOTE-NC.

Отличия от эксперимента 1 (тот же датасет v3, 31 признак, те же 15 окон, 30 попыток Optuna,
тот же выбор порога):
  * в обучающую часть каждого окна (и при финальном обучении на всём train) добавляются
    синтетические мошеннические операции (smote_sampler.TabularSMOTE); валидация, test
    и SHAP — только реальные операции;
  * scale_pos_weight = 1 (не подбирается): дисбаланс компенсирует только SMOTE.

Пропорцию выбирают по итогам smote_screening.py и передают явно:
    python smote_screening.py
    python train_exp3.py --ratio 0.1 --quick
    python train_exp3.py --ratio 0.1 --main-only

Результаты: RESULT_DIR/exp3_v3 (или exp3_v3_quick).
"""

import argparse

from experiment_core import ExperimentConfig, RunSettings, run_experiment
from smote_sampler import make_sampler


def build_config(ratio: float, k: int) -> ExperimentConfig:
    prop = "1:1" if ratio >= 1 else f"1:{1 / ratio:g}"
    return ExperimentConfig(
        name="exp3",
        title=f"Эксперимент 3: XGBoost без FE, SMOTE-NC {prop}",
        sampler=lambda p: make_sampler(p["smote_ratio"], int(p["smote_k"])),
        fixed_params={"scale_pos_weight": 1.0, "smote_ratio": ratio, "smote_k": k},
        compare_to="exp1",
        study_tag=f"smotenc_{ratio:g}",
    )


def main():
    ap = argparse.ArgumentParser(description="Эксперимент 3: XGBoost + SMOTE-NC")
    ap.add_argument("--ratio", type=float, required=True, help="фрод : легитимные после SMOTE (0.1 = 1:10, 1 = 1:1)")
    ap.add_argument("--k-neighbors", type=int, default=5)
    ap.add_argument("--quick", action="store_true", help="быстрая проверка (результаты не для диплома)")
    ap.add_argument("--trials", type=int, default=None, help="число попыток Optuna (по умолчанию 30)")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--main-only", action="store_true",
                    help="только основной вариант: подобранная конфигурация + обучение на всём train")
    args = ap.parse_args()

    s = RunSettings(quick=args.quick, n_jobs=args.n_jobs, main_only=args.main_only)
    if args.trials is not None:
        s.n_trials = args.trials
    if args.quick:
        s.n_trials = args.trials or 3
        s.bootstrap_n = 100
        s.latency_single_n = 50

    from config import RESULT_DIR
    run_experiment(build_config(args.ratio, args.k_neighbors), s, RESULT_DIR, dataset_dir=args.data_dir)


if __name__ == "__main__":
    main()