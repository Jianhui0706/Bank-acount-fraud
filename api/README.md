# api/ 后端（FastAPI + MySQL）

启动时加载一次 `models/` 里训练好的模型，之后每个请求只做预测（计划书 2.1 第 2 步）。

```
api/
├── Dockerfile
├── app/
│   ├── main.py          创建应用，启动时加载模型、建表
│   ├── settings.py      DATABASE_URL、模型目录、允许跨域的前端地址（环境变量）
│   ├── schemas.py       Pydantic 输入输出校验（30 个特征 + channel）
│   ├── dependencies.py  把模型和数据库对象交给各个接口
│   ├── routers/         每个接口一个文件
│   │   ├── health.py        GET  /health
│   │   ├── predict.py       POST /predict
│   │   ├── model_info.py    GET  /model/info
│   │   ├── predictions.py   GET  /predictions
│   │   └── sample.py        GET  /sample
│   └── db/
│       └── repository.py    INSERT / SELECT（手写 SQL；建表语句在 src/fraud_detection/database/sql/）
└── tests/               pytest：接口、输入校验、数据库读写
```

## 运行

```bash
# 方式一：docker compose（项目根目录），同时起后端和 MySQL
docker compose up --build
# 接口文档 http://localhost:8000/docs

# 方式二：本机直接跑后端（需要一个 MySQL，例如只起 compose 里的 db）
docker compose up -d db
uvicorn app.main:app --app-dir api --reload
```

## 接口

| 接口 | 方法 | 说明 |
| --- | --- | --- |
| `/health` | GET | 模型是否加载、数据库是否连得上 |
| `/predict` | POST | `{"channel": "柜台" 或 "线上", "features": {30 个特征}}` → 风险概率、风险等级、开卡建议、前 5 个原因；结果写入 predictions 表 |
| `/model/info` | GET | 训练时保存的 model_info.json（三模型指标、阈值、阈值曲线、SHAP 重要性、年龄组误报率） |
| `/predictions` | GET | 最近的评估记录；参数 `limit`（默认 20）、`risk_level`（低 / 中 / 高）、`date_from`、`date_to` |
| `/sample` | GET | 6–7 月测试数据里的一条申请（「载入示例顾客」按钮） |

柜员可以留空的四项（`intended_balcon_amount`、`current_address_months_count`、`prev_address_months_count`、`bank_months_count`）传 `null`，按缺失处理。

## 测试

```bash
pytest api/tests                                   # 接口测试，数据库用内存版代替
docker compose up -d db
docker compose exec db mysql -uroot -proot -e "CREATE DATABASE IF NOT EXISTS fraud_test; GRANT ALL ON fraud_test.* TO 'fraud'@'%'"
TEST_DATABASE_URL=mysql://fraud:fraud@127.0.0.1:3306/fraud_test pytest api/tests tests/database   # 加上真实 MySQL 的 SQL 读写测试
```

这些测试会清空库里的表，`TEST_DATABASE_URL` 不要指向有用数据的库。
