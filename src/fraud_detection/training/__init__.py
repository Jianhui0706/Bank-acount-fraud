"""训练流程（第二阶段实现）：

cross_validate.py   用 4 折 walk-forward 算一个模型的平均分（#11–#13）
tune.py             Optuna 调超参数，所有试验记录到 MLflow（#14）
train_final.py      0–5 月重训、定阈值、6–7 月只测一次、保存到 models/（#15、#18）
"""
