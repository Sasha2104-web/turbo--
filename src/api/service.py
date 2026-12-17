import joblib, json
import pandas as pd
from src import config as cfg


def load():
    d = (
        pd.read_parquet(cfg.FEATURES, columns=["weekday", "spread"])
        if cfg.FEATURES.exists()
        else pd.DataFrame(columns=["weekday", "spread"])
    )
    model = joblib.load(cfg.MODEL) if cfg.MODEL.exists() else None
    top = (
        json.loads(cfg.IMPORTANCE.read_text())["target"]
        if cfg.IMPORTANCE.exists()
        else {}
    )
    return d, model, top


def stats(d, name):
    if name.title() not in cfg.DAYS:
        return
    x = d.loc[d.weekday == cfg.DAYS.index(name.title()), "spread"]
    if len(x):
        return dict(
            count=len(x), median=x.median(), mean=x.mean(), missing=x.isna().mean()
        )


def predict(m, p):
    width = p.high - p.low
    x = dict(
        **p.model_dump(),
        spread=10000 * width / p.open,
        body=10000 * (p.close / p.open - 1),
        position=(p.close - p.low) / width if width else 0.5,
    )
    return {
        "prediction": float(m.predict(pd.DataFrame([x], columns=cfg.X))[0]),
        "unit": "bp",
    }
