"""
train_exp2.py
=============
Эксперимент 2: XGBoost с инженерией признаков (FE), без SMOTE, с подбором
гиперпараметров. Отличие от эксперимента 1 — только состав признаков
(датасет dataset_v3_fe, 41 признак, см. fe_features.py): те же строки train / test,
те же 15 окон 12 -> 3 месяца, то же число попыток Optuna, тот же выбор порога.

В конце — парное сравнение с экспериментом 1 (основной вариант tuned + full):
по тем же окнам валидации (критерий Уилкоксона) и на тех же операциях test
(разность PR-AUC с 95% ДИ парного бутстрепа). Для сравнения нужны результаты
эксперимента 1 в том же режиме (exp1_v3 для полного прогона, exp1_v3_quick для --quick).

Запуск:
    python fe_features.py                  # один раз: построить dataset_v3_fe (~10–20 мин)
    python train_exp2.py --quick           # проверка работоспособности за несколько минут
    python train_exp2.py --main-only       # основной вариант: tuned + обучение на всём train
    python train_exp2.py                   # дополнительно default и обучение на последнем окне
    python train_exp2.py --rebuild-fe      # заново построить dataset_v3_fe и запустить

Результаты: RESULT_DIR/exp2_v3 (или exp2_v3_quick).
"""

import argparse

import fe_features
from experiment_core import ExperimentConfig, RunSettings, run_experiment

CONFIG = ExperimentConfig(
    name="exp2",
    title="Эксперимент 2: XGBoost с инженерией признаков, без SMOTE",
    data_loader=fe_features.load_fe_data,
    compare_to="exp1",
)


def main():
    parser = argparse.ArgumentParser(description=CONFIG.title)
    parser.add_argument("--quick", action="store_true", help="быстрая проверка (результаты не для диплома)")
    parser.add_argument("--trials", type=int, default=None, help="число попыток Optuna (по умолчанию 30)")
    parser.add_argument("--n-jobs", type=int, default=-1, help="потоков XGBoost (по умолчанию все)")
    parser.add_argument("--data-dir", default=None, help="папка датасета с FE (по умолчанию dataset_v3_fe)")
    parser.add_argument("--rebuild-fe", action="store_true", help="заново построить датасет с FE")
    parser.add_argument("--main-only", action="store_true",
                        help="только основной вариант: подобранная конфигурация + обучение на всём train")
    args = parser.parse_args()

    s = RunSettings(quick=args.quick, n_jobs=args.n_jobs, main_only=args.main_only)
    if args.trials is not None:
        s.n_trials = args.trials
    if args.quick:
        s.n_trials = args.trials or 3
        s.bootstrap_n = 100
        s.latency_single_n = 50

    from config import RESULT_DIR
    run_experiment(CONFIG, s, RESULT_DIR, dataset_dir=args.data_dir, rebuild=args.rebuild_fe)


if __name__ == "__main__":
    main()