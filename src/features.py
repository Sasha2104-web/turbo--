import re
from collections import Counter
import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer
from src.results import *


def tokens(s):
    return re.findall("[a-z0-9]+", s.strip().lower())


def entities(s):
    return [
        re.findall(pattern, s)
        for pattern in [r"^[A-Z0-9]+(?=-)", r"(?<=-)[A-Z]+$", r"\d+"]
    ]


def lexicon():
    d = read(["symbol", "time"])
    freq = d.symbol.value_counts()
    words = Counter()
    bi = Counter()
    for name, n in freq.items():
        t = tokens(name)
        for w in t:
            words[w] += n
        for x, y in zip(t, t[1:]):
            bi[x + " " + y] += n
    print(words.most_common(30), bi.most_common(30))
    table(
        "3_06",
        pd.DataFrame(
            [
                [i + 1, *u, *v]
                for i, (u, v) in enumerate(zip(words.most_common(5), bi.most_common(5)))
            ],
            columns=["№", "Токен", "N", "Биграмма", "Частота"],
        ),
    )
    month = d.time.dt.strftime("%Y-%m")
    counts = pd.crosstab(month, d.symbol, normalize="index")
    labels = [w for w, _ in words.most_common(6) if w != "usdt"][:5]
    trends = pd.DataFrame(
        {
            w: counts.filter(regex="^" + w.upper() + "-").sum(axis=1) * 100
            for w in labels
        }
    )
    trends.plot()
    fig(
        "3p09",
        "Доля обозначений в записях",
        f"Доля {labels[0].upper()} снизилась с {trends.iloc[0,0]:.2f}% до {trends.iloc[-1,0]:.2f}%. Это состав выборки, а не доля оборота.",
        "Месяц UTC",
        "%",
    )
    vec = TfidfVectorizer(tokenizer=tokens, token_pattern=None)
    groups = d.groupby(d.time.dt.year).symbol.value_counts().unstack(fill_value=0)
    years = groups.loc[[2018, 2020, 2022]]
    mat = vec.fit_transform(
        [
            " ".join((k + " ") * int(n) for k, n in row.items())
            for _, row in years.iterrows()
        ]
    )
    for year, row in zip(years.index, mat.toarray()):
        print(year, vec.get_feature_names_out()[row.argsort()[::-1][:5]])


def run():
    q = pl.scan_parquet(CLEAN).sort(["symbol", "time"])
    c = pl.col
    q = q.with_columns(
        c("time").dt.hour().alias("hour"),
        c("time").dt.month().alias("month"),
        (c("weekday") >= 5).alias("weekend"),
        (10000 * (c("close") / c("open") - 1)).alias("body"),
        ((c("close") - c("low")) / (c("high") - c("low")))
        .fill_nan(0.5)
        .alias("position"),
        (c("taker_buy_base_asset_volume") / c("volume")).fill_nan(0).alias("buy_frac"),
        c("symbol").str.len_chars().alias("length"),
        c("symbol").str.slice(0, 1).alias("initial"),
        c("symbol").str.count_matches("[AEIOU]").alias("vowels"),
        c("symbol").str.slice(0, 1).is_in(list("ABCDEFGHIJKLM")).alias("early"),
        c("symbol").cum_count().over("symbol").alias("seen"),
        c("volume").rolling_median(24, min_samples=1).over("symbol").alias("med24"),
        c("spread").shift(-1).over("symbol").alias("target"),
        c("time").shift(-1).over("symbol").alias("future"),
    )
    q = q.with_columns(
        (c("volume") - c("med24")).alias("excess"),
        (c("target") > 100).alias("active"),
        (c("time").dt.day()).alias("day"),
        (c("time").dt.year()).alias("year"),
        (c("number_of_trades") > 0).alias("traded"),
        (c("symbol").str.contains("A")).alias("has_a"),
        c("symbol").str.slice(0, 2).alias("prefix"),
    )
    q = q.filter((c("future") - c("time")) == pl.duration(hours=1)).drop(
        [
            "future",
            "high",
            "low",
            "close",
            "taker_buy_base_asset_volume",
            "taker_buy_quote_asset_volume",
            "minutes",
            "traded",
            "year",
        ]
    )
    q.sink_parquet(FEATURES)
    print(pl.read_parquet_schema(FEATURES))


if __name__ == "__main__":
    run()
