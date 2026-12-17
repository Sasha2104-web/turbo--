"""Use an empty dedicated database. Existing tables are never overwritten."""

import sqlite3, psycopg, time
import pyarrow.parquet as pq
from src.results import *


def batches(ids):
    for batch in pq.ParquetFile(CLEAN).iter_batches(25000):
        d = batch.to_pandas()
        d["market_id"] = d.symbol.map(ids)
        d["ts"] = d.time.astype("int64") // 1000000
        d["number_of_trades"] = d.number_of_trades.astype(int)
        yield d[
            [
                "market_id",
                "ts",
                *NUM,
                "quote_asset_volume",
                "number_of_trades",
                "taker_buy_base_asset_volume",
                "taker_buy_quote_asset_volume",
                "minutes",
            ]
        ]


def bench(con, pg=False):
    start = time.perf_counter
    cur = con.cursor()
    name = "postgres" if pg else "sqlite"
    placeholder = "%s" if pg else "?"
    if not pg:
        cur.execute("PRAGMA foreign_keys=ON")
    for sql in Path(f"sql/schema_{name}.sql").read_text().split(";"):
        if sql.strip():
            cur.execute(sql)
    ids = {s: i for i, s in enumerate(sorted(read(["symbol"]).symbol.unique()), 1)}
    cur.executemany(
        "INSERT INTO market VALUES (" + placeholder + "," + placeholder + ")",
        [(i, s) for s, i in ids.items()],
    )
    con.commit()

    def load(copy=False):
        t = start()
        for d in batches(ids):
            if copy:
                with cur.copy("COPY candle FROM STDIN WITH (FORMAT CSV)") as stream:
                    stream.write(d.to_csv(index=False, header=False))
            else:
                cur.executemany(
                    "INSERT INTO candle VALUES (" + ",".join([placeholder] * 12) + ")",
                    d.itertuples(index=False, name=None),
                )
        con.commit()
        return start() - t

    insert = load()
    print(name, insert, flush=True)
    copy = None
    if pg:
        cur.execute("TRUNCATE candle")
        copy = load(True)

    def query(sql):
        times = []
        for _ in range(4):
            t = start()
            cur.execute(sql)
            r = cur.fetchall()
            times.append(start() - t)
        return r, np.median(times[1:])

    count, a = query("SELECT count(*) FROM candle")
    assert count[0][0] == pq.ParquetFile(CLEAN).metadata.num_rows
    groups, b = query(
        "SELECT symbol,count(*),avg(10000*(high-low)/open) FROM candle JOIN market ON market.id=market_id GROUP BY symbol ORDER BY symbol"
    )
    pd.DataFrame(groups).to_csv(root / (name + ".csv"), index=False)
    sql = "SELECT count(*) FROM candle WHERE ts >= 1609459200 AND ts < 1610064000"
    period, c = query(sql)
    cur.execute("CREATE INDEX by_time ON candle(ts)")
    con.commit()
    _, e = query(sql)
    size = (
        cur.execute(
            "select sum(pg_total_relation_size(oid)) from pg_class where relname in ('market','candle')"
        ).fetchone()[0]
        if pg
        else cur.execute("pragma page_count").fetchone()[0]
        * cur.execute("pragma page_size").fetchone()[0]
    )
    result = [name, insert, copy, a, b, c, e, float(size) / 1e6]
    print(result, count, groups[:1], period, flush=True)
    pd.DataFrame(
        [result],
        columns=["База", "INSERT", "COPY", "Счёт", "Группы", "Даты", "Индекс", "МБ"],
    ).to_csv(root / (name + "_time.csv"), index=False)
    con.close()


if __name__ == "__main__":
    import sys

    if "postgres" in sys.argv:
        bench(psycopg.connect(""), True)
    else:
        bench(sqlite3.connect("data/interim/binance.db"))
