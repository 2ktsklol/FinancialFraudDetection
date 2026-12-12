"""
train_exp4.py
=============
Эксперимент 4: XGBoost с инженерией признаков (FE) и балансировкой классов SMOTE-NC.

Объединяет условия экспериментов 2 и 3 (факторный план 2×2):
  * датасет dataset_v3_fe — 41 признак, как в эксперименте 2 (fe_features.py);
  * SMOTE-NC с теми же параметрами, что в эксперименте 3: пропорция 1:10, k = 5,
    scale_pos_weight = 1 (не подбирается); синтетика — только в обучающей части окна
    и при финальном обучении, валидация / test / SHAP — только реальные операции;
  * те же 15 окон 12 -> 3 месяца, 30 попыток Optuna (попытка 0 — исходная конфигурация),
    тот же выбор порога по OOF.

Особенности SMOTE-NC на признаках с FE (smote_sampler.py, пп. 5–7 описания):
  * пропуски признаков истории и amount_to_limit — маска пропусков как категориальный
    признак, у синтетики в отмеченных признаках снова NaN (XGBoost обрабатывает их, как в эксп. 2);
  * бинарные признаки (is_refund, is_foreign_merchant, is_new_merchant, is_new_mcc,
    is_new_state) — категориальные, мода среди соседей;
  * у синтетических строк пересчитываются is_foreign_merchant, is_new_state (онлайн -> пропуск)
    и amount_to_limit;
  * целочисленные признаки (счётчики, час, признаки в годах) округляются.

Запуск (dataset_v3_fe уже построен для эксперимента 2):
    python train_exp4.py --quick           # проверка работоспособности
    python train_exp4.py --main-only       # основной вариант: tuned + обучение на всём train
    python train_exp4.py                   # дополнительно default и обучение на последнем окне

Результаты: RESULT_DIR/exp4_v3 (или exp4_v3_quick).
"""

import argparse

import fe_features
from experiment_core import ExperimentConfig, RunSettings, run_experiment
from smote_sampler import FE_BINARY_FEATURES, make_sampler


def fe_sampler(params: dict, verbose: bool = False, cache: bool = True):
    return make_sampler(params["smote_ratio"], int(params["smote_k"]), verbose=verbose, cache=cache,
                        binary_features=FE_BINARY_FEATURES, derived="fe")


def build_config(ratio: float, k: int) -> ExperimentConfig:
    prop = "1:1" if ratio >= 1 else f"1:{1 / ratio:g}"
    return ExperimentConfig(
        name="exp4",
        title=f"Эксперимент 4: XGBoost с инженерией признаков, SMOTE-NC {prop}",
        data_loader=fe_features.load_fe_data,
        sampler=fe_sampler,
        fixed_params={"scale_pos_weight": 1.0, "smote_ratio": ratio, "smote_k": k},
        compare_to="exp1",
        study_tag=f"smotenc_{ratio:g}",
    )


def main():
    ap = argparse.ArgumentParser(description="Эксперимент 4: XGBoost + FE + SMOTE-NC")
    ap.add_argument("--ratio", type=float, default=0.1,
                    help="фрод : легитимные после SMOTE-NC (по умолчанию 0.1 = 1:10, как в эксперименте 3)")
    ap.add_argument("--k-neighbors", type=int, default=5)
    ap.add_argument("--quick", action="store_true", help="быстрая проверка (результаты не для диплома)")
    ap.add_argument("--trials", type=int, default=None, help="число попыток Optuna (по умолчанию 30)")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--data-dir", default=None, help="папка датасета с FE (по умолчанию dataset_v3_fe)")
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