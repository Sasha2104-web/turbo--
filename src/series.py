from src.results import *
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf


def run():
    d = read(["time", "weekday", "spread"])
    a = d.resample("D", on="time").spread.median()
    s = a.interpolate()
    r = s.rolling(7).mean()
    e = s.ewm(span=7).mean()
    plt.plot(s, label="День", alpha=0.5)
    plt.plot(r, label="Среднее")
    plt.plot(e, label="EWMA")
    plt.legend()
    fig(
        "3p04",
        "Сглаживание за неделю",
        f"Стандартное отклонение снижается с {s.std():.1f} до {r.std():.1f} б.п. при усреднении.",
        "Дата UTC",
        "б.п.",
    )
    parts = seasonal_decompose(s, period=7)
    res = parts.resid.dropna()
    dev = (res - res.median()).abs()
    out = res[dev > 3 * 1.4826 * dev.median()]
    print(out.index.strftime("%Y-%m-%d").tolist())
    change = s.rolling(28).mean().shift(-27) - s.rolling(28).mean().shift(1)
    day = change.abs().idxmax()
    f, axes = plt.subplots(3, 1, figsize=(10, 6))
    for ax, x, label in zip(
        axes,
        [parts.trend, parts.seasonal.head(28), res],
        ["Тренд", "Цикл · 28 дней", "Остаток"],
    ):
        ax.plot(x)
        ax.set_ylabel(label)
    axes[-1].scatter(out.index, out, c="#d66032", s=5)
    fig(
        "3p05",
        "Аддитивная декомпозиция, б.п.",
        f"У {len(out)} дней остаток выходит за три робастных стандартных отклонения.",
    )
    diff = s.diff().dropna()
    ac = pd.Series({i: diff.autocorr(i) for i in range(1, 15)})
    lag = ac.abs().idxmax()
    plot_acf(diff, lags=14, zero=False, title="")
    fig(
        "3p06",
        "Автокорреляция первых разностей",
        f"Наибольший модуль при лаге {lag} дн., коэффициент {ac[lag]:.3f}.",
        "Дней",
        "ACF",
    )
    table(
        "3_04",
        {
            "Показатель": [
                "Дневная медиана",
                "Пустых",
                "Окно / цикл",
                "Пик ACF",
                "Выбросы · первые даты",
                "Сдвиг двух 28-дневных средних",
            ],
            "Результат": [
                f"{len(s)} дней",
                a.isna().sum(),
                "7 / 7 дней",
                f"{lag} ({ac[lag]:.3f})",
                str(len(out)) + " · " + str(list(out.index[:3].strftime("%Y-%m-%d"))),
                f"{day.date()} ({change[day]:+.1f} б.п.), причина не установлена",
            ],
        },
    )
    idx = pd.concat(
        {DAYS[i]: s[s.index.weekday == i].resample("W").median() for i in [0, 5, 6]},
        axis=1,
    ).dropna()
    idx = idx / idx.head(4).mean() * 100
    idx.plot()
    fig(
        "3p07",
        "Индексы по неделям",
        f"На последней неделе впереди {idx.iloc[-1].idxmax()} с индексом {idx.iloc[-1].max():.1f}.",
        "Неделя",
        "Первые 4 = 100",
    )
    train, test = s.iloc[:-7], s.iloc[-7:]
    rows = []
    plt.plot(train.tail(28), label="История")
    plt.plot(test, label="Факт", lw=3)
    for name, y in [
        ("Последнее", np.repeat(train.iloc[-1], 7)),
        ("Сезонный", train.tail(7).values),
        ("Среднее", np.repeat(train.tail(7).mean(), 7)),
    ]:
        err = (test - y).abs()
        rows.append([name, 7, err.mean(), 100 * (err / test.replace(0, np.nan)).mean()])
        plt.plot(test.index, y, "--", label=name)
    plt.legend()
    plt.xticks(rotation=20)
    table("3_05", pd.DataFrame(rows, columns=["Правило", "Дней", "MAE", "MAPE, %"]))
    fig(
        "3p08",
        "Последние семь дней вне обучения",
        f"Минимум MAE даёт правило «{min(rows,key=lambda x:x[2])[0]}». Последний день может быть неполным.",
        "Дата UTC",
        "б.п.",
    )


if __name__ == "__main__":
    run()
