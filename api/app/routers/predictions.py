"""GET /predictions：用 SQL 的 SELECT 查询最近的评估记录，可按日期、风险等级筛选（用户故事 3）。"""

from datetime import date
from typing import Annotated

from fastapi import APIRouter, Query

from app.dependencies import StoreDep
from app.schemas import PredictionRecord, RiskLevel

router = APIRouter(tags=["predictions"])


@router.get("/predictions", response_model=list[PredictionRecord])
def recent_predictions(
    store: StoreDep,
    limit: Annotated[int, Query(ge=1, le=200)] = 20,
    risk_level: RiskLevel | None = None,
    date_from: Annotated[date | None, Query(description="起始日期（含），例如 2026-12-06")] = None,
    date_to: Annotated[date | None, Query(description="结束日期（含）")] = None,
) -> list[dict]:
    return store.recent(limit=limit, risk_level=risk_level, date_from=date_from, date_to=date_to)
