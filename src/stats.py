from src.results import *
from scipy.stats import kruskal, mannwhitneyu
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportions_ztest
from itertools import combinations


def boot(a, rng):
    # Exact order statistics of n draws from the empirical CDF via uniform spacings.
    x = np.sort(a)
    n = len(x)
    k = (n + 1) // 2
    u = rng.beta(k, n + 1 - k, 2000)
    b = x[(n * u).astype(int)]
    return (
        b
        if n % 2
        else (b + x[(n * (u + (1 - u) * rng.beta(1, n - k, 2000))).astype(int)]) / 2
    )


def ci(x):
    return " … ".join(f"{v:.3f}" for v in np.quantile(x, [0.025, 0.975]))


def run():
    d = read(
        [
            "time",
            "symbol",
            "weekday",
            "spread",
            "volume",
            "number_of_trades",
            "quote_asset_volume",
            "close",
            "minutes",
            "open",
            "high",
            "low",
            "taker_buy_base_asset_volume",
            "taker_buy_quote_asset_volume",
        ]
    )
    a = d.spread
    rng = np.random.default_rng(42)
    l = np.log1p(a)
    table(
        "3_02",
        {
            "Среднее": [a.mean()],
            "Медиана": a.median(),
            "Асимм.": a.skew(),
            "log1p": l.skew(),
            "95% ДИ": ci(boot(a, rng)),
            "B": 2000,
        },
    )
    _, ax = plt.subplots(1, 2)
    for axis, x, name in zip(ax, [a, l], ["Размах, б.п.", "log(1 + размах)"]):
        axis.hist(x, 100)
        axis.set(xlabel=name, ylabel="Частота")
    fig(
        "3p01",
        "Две шкалы размаха",
        f"Логарифмирование меняет асимметрию с {a.skew():.2f} до {l.skew():.2f}.",
    )
    groups = [x.spread.values for _, x in d.groupby("weekday")]
    pairs = list(combinations(range(7), 2))
    ps = [mannwhitneyu(groups[i], groups[j]).pvalue for i, j in pairs]
    holm = multipletests(ps, method="holm")
    print([(DAYS[i], DAYS[j], float(p)) for (i, j), p in zip(pairs, holm[1])])
    before = d.time < pd.Timestamp("2020-05-12", tz="UTC")
    rates = [(a[mask] > 100) for mask in [~before, before]]
    z, p = proportions_ztest([x.sum() for x in rates], [len(x) for x in rates])
    diff = np.median(groups[5]) - np.median(groups[0])
    gap = np.ptp(list(map(np.median, groups)))
    delta = 100 * (rates[0].mean() - rates[1].mean())
    rows = []
    for name, pv, eff, info, t in [
        (
            "Сб − Пн · U",
            ps[pairs.index((0, 5))],
            diff,
            ci(boot(groups[5], rng) - boot(groups[0], rng)) + " б.п.",
            1,
        ),
        (
            "Дни · H",
            kruskal(*groups).pvalue,
            gap,
            f"{holm[0].sum()} из 21 пар (Холм)",
            1,
        ),
        ("После − до · z", p, delta, "процентных пунктов", 2),
    ]:
        rows.append(
            [
                name,
                f"{pv:.3g}" if pv else "<1e-300",
                eff,
                info,
                ("H0 отклонена" if pv < 0.05 else "H0 сохранена")
                + (", порог пройден" if abs(eff) >= t else ", малый эффект"),
            ]
        )
    table(
        "3_03",
        pd.DataFrame(
            rows, columns=["Сравнение", "p", "Эффект", "ДИ / пояснение", "Вывод"]
        ),
    )
    cols = d.select_dtypes("number").columns
    x = d[cols].corr()
    y = d[cols].corr("spearman")
    print(x, y)
    v = x - y
    i, j = v.abs().stack().idxmax()
    v.index = v.columns = [
        "день",
        "размах",
        "объём",
        "сделки",
        "оборот",
        "закрытие",
        "минуты",
        "откр.",
        "макс.",
        "мин.",
        "покупки",
        "сумма пок.",
    ]
    plt.figure(figsize=(10, 7))
    heat(v, ".2f")
    fig(
        "3p02",
        "Корреляции · Пирсон минус Спирмен",
        f"Сильнее всего расходятся {i} и {j}. Пирсон {x.loc[i,j]:.3f}, Спирмен {y.loc[i,j]:.3f}.",
    )
    q = d.groupby(["symbol", "weekday"]).spread.median().unstack()
    dif = (q[5] - q[0]).dropna().sort_values()
    plt.bar(range(len(dif)), dif)
    plt.axhline(diff, color="#cf572e", label="Все пары")
    plt.legend()
    fig(
        "3p03",
        "Проверка парадокса Симпсона",
        f"Общая разность {diff:.2f} б.п. Противоположный знак у {(dif*diff<0).sum()} из {len(dif)} пар. Полного разворота нет.",
        "Пары по возрастанию разности",
        "Сб − Пн, б.п.",
    )


if __name__ == "__main__":
    run()
