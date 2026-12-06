"""GET /sample：从 6–7 月测试数据里取一条申请，供评估页的「载入示例顾客」按钮使用（2.2）。"""

from fastapi import APIRouter

from app.dependencies import PredictorDep
from app.schemas import SampleResponse

router = APIRouter(tags=["sample"])


@router.get("/sample", response_model=SampleResponse)
def sample(predictor: PredictorDep, seed: int | None = None) -> SampleResponse:
    return SampleResponse(features=predictor.sample_application(seed=seed))
