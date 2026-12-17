from src.models import sample
from src.results import *
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


def run():
    cols = ["spread", "body", "position", "buy_frac", "number_of_trades"]
    d = sample(cols + ["time", "weekday", "target"], 20000)
    x = StandardScaler().fit_transform(d[cols])
    rows = []
    labels = {}
    for k in range(2, 11):
        m = KMeans(k, random_state=42, n_init=10).fit(x)
        labels[k] = m.labels_
        rows.append(
            [
                "KMeans",
                k,
                m.inertia_,
                silhouette_score(x, m.labels_, sample_size=2500, random_state=42),
                0,
            ]
        )
    k = max(rows, key=lambda a: a[3])[1]
    dist = NearestNeighbors(n_neighbors=10).fit(x).kneighbors(x)[0][:, -1]
    eps = np.quantile(dist, 0.81)
    db = DBSCAN(eps=eps, min_samples=10).fit_predict(x)
    good = db >= 0
    rows.append(
        [
            f"DBSCAN ε={eps:.3f}",
            len(set(db[good])),
            None,
            (
                silhouette_score(x[good], db[good], sample_size=2500, random_state=42)
                if len(set(db[good])) > 1
                else None
            ),
            1 - good.mean(),
        ]
    )
    table(
        "3_08", pd.DataFrame(rows, columns=["Метод", "k", "Инерция", "Силуэт", "Шум"])
    )
    _, axes = plt.subplots(1, 2)
    for j, name in enumerate(["Инерция", "Силуэт"]):
        axes[j].plot(range(2, 11), [a[j + 2] for a in rows[:-1]], "o-")
        axes[j].set(xlabel="k", ylabel=name)
    fig(
        "3p10",
        "Выбор числа сегментов",
        f"Максимум силуэта у k={k}. DBSCAN пометил {1-good.mean():.1%} наблюдений как шум.",
    )
    p = PCA(2)
    u = p.fit_transform(x)
    d["segment"] = labels[k]
    plt.scatter(*u.T, c=labels[k], cmap="viridis", s=3, alpha=0.5)
    ct = pd.crosstab(d.segment, d.weekday)
    print(ct)
    fig(
        "3p11",
        "Проекция PCA",
        f"Две компоненты объясняют {sum(p.explained_variance_ratio_):.1%} дисперсии. Каждый сегмент включает все семь дней недели, однозначного соответствия нет.",
        *[f"PC{i+1} ({v:.1%})" for i, v in enumerate(p.explained_variance_ratio_)],
    )
    profile = []
    for j, g in d.groupby("segment"):
        a = pd.Series(x[g.index].mean(0), index=cols)
        key = a.abs().idxmax()
        profile.append(
            [
                j,
                len(g),
                len(g) / len(x),
                g.spread.median(),
                g.target.median(),
                key
                + (" выше" if a[key] > 0 else " ниже")
                + f" среднего ({a[key]:+.2f} σ)",
            ]
        )
    table(
        "3_09",
        pd.DataFrame(profile, columns=["№", "N", "Доля", "Размах", "Цель", "Профиль"]),
    )


if __name__ == "__main__":
    run()
