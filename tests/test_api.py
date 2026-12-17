import joblib, pytest, json, pandas as pd
from sklearn.dummy import DummyRegressor
from fastapi.testclient import TestClient
from src.api.main import app
from src import config as cfg

body = dict(
    open=10,
    high=11,
    low=9,
    close=10,
    volume=100,
    number_of_trades=8,
    hour=15,
    weekday=0,
)


@pytest.fixture
def api_env(tmp_path, monkeypatch):
    for k in ["FEATURES", "MODEL", "IMPORTANCE"]:
        monkeypatch.setattr(cfg, k, tmp_path / k)
    pd.DataFrame(dict(weekday=[0, 0], spread=[1.0, 3.0])).to_parquet(cfg.FEATURES)
    joblib.dump(DummyRegressor().fit([[1], [2]], [3, 4]), cfg.MODEL)
    cfg.IMPORTANCE.write_text(json.dumps({"target": {x: 1 for x in cfg.X}}))
    with TestClient(app) as c:
        yield c


def test_health(api_env):
    r = api_env.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"]


def test_group_stats(api_env):
    assert api_env.get("/groups/Пн/stats").json() == dict(
        count=2, median=2, mean=2, missing=0
    )


def test_group_unknown(api_env):
    assert api_env.get("/groups/NA/stats").status_code == 404


def test_top_limit(api_env):
    assert len(api_env.get("/features/top?limit=5").json()) == 5
    assert api_env.get("/features/top?limit=0").status_code == 422


def test_predict_ok(api_env):
    r = api_env.post("/predict", json=body)
    assert r.status_code == 200 and isinstance(r.json()["prediction"], float)


def test_predict_invalid(api_env):
    for bad in [dict(volume=-1), dict(other=3), dict(high=1), dict(hour=24)]:
        assert api_env.post("/predict", json=body | bad).status_code == 422


def test_predict_no_model(api_env):
    cfg.MODEL.unlink()
    with TestClient(app) as c:
        assert c.post("/predict", json=body).status_code == 503
