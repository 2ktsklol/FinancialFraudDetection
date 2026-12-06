"""
train_exp1.py
=============
Эксперимент 1: XGBoost без инженерии признаков и без SMOTE, с подбором
гиперпараметров. Базовый уровень (baseline) для экспериментов 2–4.

Вся логика — в experiment_core.py (общая для всех экспериментов): скользящее окно
12 -> 3 месяца с шагом 3 (15 фолдов), Optuna, порог по out-of-fold предсказаниям,
финальное обучение на последнем окне и на всём очищенном train, оценка на test.

Запуск:
    python train_exp1.py --quick           # проверка работоспособности за несколько минут
    python train_exp1.py                   # 30 попыток подбора (~1–1,5 ч)
    python train_exp1.py --rebuild         # заново выполнить стандартную предобработку
    python train_exp1.py --main-only       # только основной вариант: tuned + обучение на всём train

Результаты: RESULT_DIR/exp1_v3 (или exp1_v3_quick); v3 — версия общего датасета.
"""

import argparse

from experiment_core import ExperimentConfig, RunSettings, run_experiment

CONFIG = ExperimentConfig(
    name="exp1",
    title="Эксперимент 1: XGBoost без FE и без SMOTE",
)


def main():
    parser = argparse.ArgumentParser(description=CONFIG.title)
    parser.add_argument("--quick", action="store_true", help="быстрая проверка (результаты не для диплома)")
    parser.add_argument("--trials", type=int, default=None, help="число попыток Optuna (по умолчанию 30)")
    parser.add_argument("--n-jobs", type=int, default=-1, help="потоков XGBoost (по умолчанию все)")
    parser.add_argument("--data-dir", default=None, help="папка общего датасета (по умолчанию dataset_v3)")
    parser.add_argument("--rebuild", action="store_true", help="заново выполнить стандартную предобработку")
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
    run_experiment(CONFIG, s, RESULT_DIR, dataset_dir=args.data_dir, rebuild=args.rebuild)


if __name__ == "__main__":
    main()