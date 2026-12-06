"""训练流程（命令行运行，在项目根目录）：

    data.py             读 Base，切出 0–5 月和 6–7 月
    cross_validate.py   4 折 walk-forward 打分；PCA 对比、新特征对比（工单 09、11–13）
    tune.py             Optuna 调超参数，记录到 MLflow（工单 14）
    train_final.py      0–5 月重训、定阈值、6–7 月只测一次、SHAP、公平性、保存（工单 15–18）
    tracking.py         MLflow 设置

顺序：cross_validate → tune → train_final
"""
