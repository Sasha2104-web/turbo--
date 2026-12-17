from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()
CLEAN = Path("data/processed/clean.parquet")
FEATURES = Path(os.getenv("FEATURES_PATH", "data/processed/features.parquet"))
MODEL = Path(os.getenv("MODEL_PATH", "models/regressor.joblib"))
IMPORTANCE = Path(os.getenv("IMPORTANCE_PATH", "models/importance.json"))
NUM = ["open", "high", "low", "close", "volume"]
SCHEMA = {
    "time": "datetime64[ns, UTC]",
    "symbol": "category",
    **dict.fromkeys(NUM, "float64"),
}
X = [
    "spread",
    "body",
    "position",
    "volume",
    "number_of_trades",
    "weekday",
    "hour",
    "open",
]
DAYS = "Пн Вт Ср Чт Пт Сб Вс".split()
