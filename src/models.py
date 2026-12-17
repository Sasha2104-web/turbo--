import joblib, json
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    HistGradientBoostingClassifier,
)
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    f1_score,
    confusion_matrix,
    accuracy_score,
    r2_score,
    mean_squared_error,
)
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.inspection import permutation_importance
from src.results import *


def sample(cols, n=40000):
    import polars as pl

    return (
        pl.read_parquet(FEATURES, columns=cols)
        .sample(n=n, seed=42)
        .sort("time")
        .to_pandas()
    )


def run():
    MODEL.parent.mkdir(exist_ok=True, parents=True)
    d = sample(X + ["time", "target", "active"])
    t = d.time.iloc[32000]
    tr = d[d.time < t - pd.Timedelta(hours=1)]
    te = d[d.time >= t]
    print(len(tr), len(te), t)
    x, z = tr[X], te[X]
    rows = []
    imps = {}
    cv = [
        (
            a[
                d.time.iloc[a].values
                < d.time.iloc[b[0]].to_datetime64() - np.timedelta64(1, "h")
            ],
            b,
        )
        for a, b in TimeSeriesSplit(5).split(x)
    ]
    for target, candidates, score, path in [
        (
            "target",
            [
                DummyRegressor(strategy="median"),
                Ridge(),
                HistGradientBoostingRegressor(
                    loss="absolute_error", random_state=42, max_iter=70
                ),
            ],
            "neg_mean_absolute_error",
            MODEL,
        ),
        (
            "active",
            [
                DummyClassifier(strategy="most_frequent"),
                LogisticRegression(max_iter=1000),
                HistGradientBoostingClassifier(random_state=42, max_iter=70),
            ],
            "f1_macro",
            MODEL.parent / "classifier.joblib",
        ),
    ]:
        y, w = tr[target], te[target]
        best = -np.inf
        for est in candidates:
            pipe = make_pipeline(StandardScaler(), est)
            scores = cross_val_score(pipe, x, y, scoring=score, cv=cv)
            pipe.fit(x, y)
            pred = pipe.predict(z)
            if target == "target":
                value = mean_absolute_error(w, pred)
                print("RMSE, R²", mean_squared_error(w, pred) ** 0.5, r2_score(w, pred))
            else:
                value = f1_score(w, pred, average="macro")
                print(
                    "Accuracy, матрица",
                    accuracy_score(w, pred),
                    confusion_matrix(w, pred),
                )
            rows.append(
                [
                    target,
                    type(est).__name__,
                    f"{abs(scores.mean()):.4f} ± {scores.std():.4f}",
                    value,
                ]
            )
            if scores.mean() > best:
                best = scores.mean()
                winner = pipe
        joblib.dump(winner, path)
        importance = permutation_importance(
            winner, z, w, scoring=score, n_repeats=5, random_state=42
        )
        imps[target] = dict(
            sorted(zip(X, importance.importances_mean.tolist()), key=lambda x: -x[1])
        )
    IMPORTANCE.write_text(json.dumps(imps, indent=2))
    table(
        "3_10", pd.DataFrame(rows, columns=["Цель", "Модель", "CV · 5 блоков", "Тест"])
    )
    depth = []
    for k in [1, 2, 4, 8, 16, None]:
        model = DecisionTreeRegressor(max_depth=k, random_state=42).fit(x, tr.target)
        depth.append(
            [
                str(k or "∞"),
                mean_absolute_error(tr.target, model.predict(x)),
                mean_absolute_error(te.target, model.predict(z)),
            ]
        )
    frame = pd.DataFrame(depth, columns=["Глубина", "Обучение", "Тест"])
    table("3_11", frame)
    frame.set_index("Глубина").plot(marker="o")
    fig(
        "3p12",
        "Глубина дерева",
        f"У полного дерева ошибка теста {depth[-1][2]:.2f} б.п. при обучающей {depth[-1][1]:.2f}.",
        "Глубина",
        "MAE, б.п.",
    )
    v = pd.Series(imps["target"])
    v[::-1].plot.barh()
    fig(
        "3p13",
        "Перестановочная важность · регрессия",
        f"Самый важный признак {v.index[0]}. Перемешивание увеличивает MAE на {v.iloc[0]:.2f} б.п.",
        "Рост MAE, б.п.",
    )
    table("3_12", v.head().rename_axis("Признак").reset_index(name="Рост MAE"))


if __name__ == "__main__":
    run()
