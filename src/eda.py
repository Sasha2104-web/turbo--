from src.results import *
from time import perf_counter


def anomaly(a, rule):
    q, r = a.quantile([0.25, 0.75])
    m = (
        ~a.between(q - 1.5 * (r - q), r + 1.5 * (r - q))
        if rule == "IQR"
        else (a - a.mean()).abs() > 3 * a.std()
    )
    return m, int(m.sum())


def aggregate(d):
    return (
        d.groupby("weekday")
        .spread.agg(["size", "median", "mean", lambda a: a.isna().mean()])
        .set_axis(DAYS)
        .set_axis(["N", "Медиана", "Среднее", "Пропуски"], axis=1)
    )


def metric(x, loop=False):
    return sum(abs(float(v)) for v in x) / len(x) if loop else np.abs(x).mean()


def run():
    d = read(["time", "weekday", "spread"])
    a = d.spread
    t = a.describe().rename({"count": "N"})
    t["Пропуски"] = a.isna().sum()
    t["Асимметрия"] = a.skew()
    table("2_1", t.rename_axis("Показатель").reset_index(name="б.п. / число"))
    s = d.resample("D", on="time").spread.agg(["size", "median", "mean"])
    s.index = s.index.date
    s.to_csv("data/interim/daily.csv")
    table("2_2", s.iloc[[0, 1, len(s) // 2, -2, -1]].rename_axis("UTC").reset_index())
    g = aggregate(d)
    table("2_3", g.rename_axis("День").reset_index())
    p = d.pivot_table(
        index="weekday", columns=d.time.dt.year, values="spread", aggfunc="median"
    )
    p.index = DAYS
    p.to_csv("data/interim/pivot.csv")
    i, n = anomaly(a, "IQR")
    z, m = anomaly(a, "Z")
    table(
        "2_4",
        {
            "Правило": ["IQR × 1,5", "|z| > 3", "Оба", "Только IQR", "Только z"],
            "N": [n, m, (i & z).sum(), (i & ~z).sum(), (z & ~i).sum()],
        },
    )
    x = a.to_numpy()
    assert np.isclose(metric(x), metric(x, True))
    times = []
    for loop in [True, False]:
        for j in range(4):
            start = perf_counter()
            r = metric(x, loop)
            elapsed = perf_counter() - start
            if not j:
                vals = []
            else:
                vals.append(elapsed * 1000)
        times.append(np.median(vals))
    table(
        "2_5",
        {
            "Метод": ["Цикл", "NumPy"],
            "N": len(a),
            "Средний модуль": r,
            "мс": times,
            "Ускорение": [1, times[0] / times[1]],
        },
    )
    notes = [
        f"Медиана {a.median():.1f} б.п., среднее {a.mean():.1f}. Правый хвост тянет среднее вверх.",
        f"В субботу медиана {g.iloc[5,1]:.1f} б.п., в понедельник {g.iloc[0,1]:.1f}.",
        f'Пик дневной медианы {s["median"].max():.1f} б.п. пришёлся на {s["median"].idxmax()}.',
        f"Максимальная медиана у группы {g.Медиана.idxmax()} ({g.Медиана.max():.1f} б.п.).",
        f"Наибольшая медиана в ячейке {p.stack().idxmax()[0]}, {int(p.stack().idxmax()[1])} равна {p.max().max():.1f} б.п.",
        f"Оба правила выделили {(i&z).sum()} свечей. Эти часы сохранены, поскольку сильное движение цены допустимо.",
    ]
    titles = [
        "Часовой размах · до 99-го процентиля",
        "Разброс по дням недели · без отдельных выбросов",
        "Дневная медиана",
        "Типичный размах",
        "Медианы по годам, б.п.",
        "Аномальные свечи по дням",
    ]
    axes = [
        ("Размах, б.п.", "Частота"),
        ("День UTC", "б.п."),
        ("Дата UTC", "б.п."),
        ("День UTC", "б.п."),
        ("Год", "День"),
        ("Дата UTC", "Свечей"),
    ]

    def save(j):
        fig("2p" + str(j), titles[j], notes[j], *axes[j])

    plt.hist(x, bins=80, range=(0, a.quantile(0.99)))
    save(0)
    plt.boxplot(
        [a[d.weekday == j] for j in range(7)], tick_labels=DAYS, showfliers=False
    )
    save(1)
    plt.plot(s.index, s["median"])
    save(2)
    plt.bar(DAYS, g.Медиана)
    save(3)
    heat(p)
    save(4)
    for mask, label in [(i, "IQR"), (z, "z")]:
        y = d[mask].resample("D", on="time").size()
        plt.plot(y.index, y, label=label)
    plt.legend()
    save(5)
    table(
        "2_6",
        pd.DataFrame(
            [[j + 1, *axes[j], notes[j]] for j in range(6)],
            columns=["№", "X", "Y", "Наблюдение"],
        ),
    )


if __name__ == "__main__":
    run()
