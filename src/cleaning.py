"""One independent Binance market per input file, timestamps in UTC."""

import polars as pl
from src.config import *

EXTRA = [
    "quote_asset_volume",
    "number_of_trades",
    "taker_buy_base_asset_volume",
    "taker_buy_quote_asset_volume",
]


def normalize(d, symbol):
    return (
        d.rename({x: x.strip().lower().replace(" ", "_") for x in d.columns})
        .rename({"open_time": "time"})
        .with_columns(
            pl.col("time")
            .cast(pl.Datetime("us"), strict=False)
            .dt.replace_time_zone("UTC"),
            pl.lit(symbol.strip().upper()).alias("symbol"),
            pl.col(NUM + EXTRA).cast(pl.Float64, strict=False).fill_nan(None),
        )
    )


def valid(d):
    from datetime import datetime, timezone

    return d.filter(
        pl.all_horizontal(pl.col(NUM + EXTRA).is_finite()),
        pl.col("low") > 0,
        pl.col("high") >= pl.max_horizontal("open", "close"),
        pl.col("low") <= pl.min_horizontal("open", "close"),
        pl.min_horizontal(["volume"] + EXTRA) >= 0,
        pl.col("time").is_between(
            datetime(2017, 7, 1, tzinfo=timezone.utc), datetime.now(timezone.utc)
        ),
    )


def unique(d):
    if d["time"].is_sorted() and (d["time"].diff().dt.total_seconds().min() or 0) > 0:
        return d
    return d.unique("time", keep="first").sort("time")


def hourly(d):
    return (
        d.sort("time")
        .group_by_dynamic("time", every="1h")
        .agg(
            pl.col("symbol").first(),
            pl.col("open").first(),
            pl.col("high").max(),
            pl.col("low").min(),
            pl.col("close").last(),
            pl.col(["volume"] + EXTRA).sum(),
            pl.len().alias("minutes"),
        )
        .with_columns(
            (10000 * (pl.col("high") - pl.col("low")) / pl.col("open")).alias("spread"),
            (pl.col("time").dt.weekday() - 1).alias("weekday"),
        )
    )
