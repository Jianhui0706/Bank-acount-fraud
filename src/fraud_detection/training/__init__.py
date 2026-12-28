"""Training steps (run from the command line in the project root):

    data.py             read Base and split into months 0-5 and 6-7
    cross_validate.py   4-fold walk-forward scores; tests of PCA and of the new features
    tune.py             tune hyperparameters with Optuna, logged to MLflow
    train_final.py      retrain on months 0-5, set thresholds, test once on 6-7, SHAP, fairness, save
    tracking.py         MLflow settings

Order: cross_validate -> tune -> train_final
"""
