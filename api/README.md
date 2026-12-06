# api/ 后端（FastAPI）

第三阶段（#19–#23）实现。规划的结构：

```
api/
├── Dockerfile
├── app/
│   ├── main.py          创建应用，启动时加载 models/ 里的模型一次
│   ├── schemas.py       Pydantic 输入输出校验
│   ├── routers/         每个接口一个文件
│   │   ├── health.py        GET  /health
│   │   ├── predict.py       POST /predict
│   │   ├── model_info.py    GET  /model/info
│   │   ├── predictions.py   GET  /predictions
│   │   └── sample.py        GET  /sample
│   └── db/
│       ├── schema.sql       CREATE TABLE predictions
│       └── repository.py    INSERT / SELECT（手写 SQL）
└── tests/               后端 pytest（#22）
```
