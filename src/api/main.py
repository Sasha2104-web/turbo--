from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Query
from src.api import service
from src.api.schemas import PredictIn


@asynccontextmanager
async def lifespan(app):
    app.state.data, app.state.model, app.state.top = service.load()
    yield


app = FastAPI(title="Binance · часовой размах", version="1.0", lifespan=lifespan)


@app.get("/health")
def health():
    return dict(
        status="ok",
        model_loaded=app.state.model is not None,
        rows=len(app.state.data),
        version="1.0",
    )


@app.get("/groups/{name}/stats")
def group_stats(name: str):
    result = service.stats(app.state.data, name)
    if result is None:
        raise HTTPException(
            404, "Группа не найдена. Используйте Пн, Вт, Ср, Чт, Пт, Сб или Вс."
        )
    return result


@app.get("/features/top")
def top_features(limit: int = Query(10, ge=1, le=10)):
    return [
        {"name": k, "importance": v} for k, v in list(app.state.top.items())[:limit]
    ]


@app.post("/predict")
def predict(request: PredictIn):
    if app.state.model is None:
        raise HTTPException(503, "Модель не загружена")
    return service.predict(app.state.model, request)
