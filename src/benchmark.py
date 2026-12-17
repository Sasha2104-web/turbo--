from src.results import *
from time import perf_counter
import tempfile, psutil, threading, polars as pl


def measure(fn):
    fn()
    times = []
    peaks = []
    for _ in range(3):
        proc = psutil.Process()
        peak = [proc.memory_info().rss]
        stop = threading.Event()

        def watch():
            while not stop.wait(0.001):
                peak[0] = max(peak[0], proc.memory_info().rss)

        th = threading.Thread(target=watch)
        th.start()
        t = perf_counter()
        value = fn()
        times.append(1000 * (perf_counter() - t))
        peaks.append(max(peak[0], proc.memory_info().rss) / 1e6)
        stop.set()
        th.join()
        del value
    return np.median(times), max(peaks)


def run():
    files = sorted(Path("data/raw").glob("*.parquet"))[:10]
    d = pd.concat(
        [
            pl.scan_parquet(f).head(20000).collect().to_pandas().assign(symbol=f.stem)
            for f in files
        ],
        ignore_index=True,
    )
    d.open_time = d.open_time.astype(str)
    d.info(memory_usage="deep")
    print(d.memory_usage(deep=True), d.nunique() / len(d))
    typed = d.copy()
    typed.symbol = typed.symbol.astype("category")
    typed.open_time = pd.to_datetime(typed.open_time, utc=True)
    with tempfile.TemporaryDirectory(dir="data/interim") as tmp:
        p = Path(tmp) / "test"
        rows = []
        for name in ["parquet", "feather", "pickle"]:
            w = measure(lambda: getattr(d, "to_" + name)(p))[0]
            r = measure(lambda: getattr(pd, "read_" + name)(p))[0]
            rows.append([name, p.stat().st_size / 1e6, w, r])
            if name == "parquet":
                rows.append(
                    [
                        "3 столбца",
                        None,
                        None,
                        measure(
                            lambda: pd.read_parquet(
                                p, columns=["symbol", "volume", "open"]
                            )
                        )[0],
                    ]
                )
        table(
            "1_6",
            pd.DataFrame(rows, columns=["Формат", "МБ", "Запись, мс", "Чтение, мс"]),
        )
        plt.bar([x[0] for x in rows], [x[-1] for x in rows])
        fig(
            "1p6",
            "Чтение 200 000 строк",
            "Быстрее всего читается "
            + min(rows, key=lambda a: a[-1])[0]
            + ". Для проекта важна выборка отдельных полей.",
            "Формат",
            "мс",
        )
        rows = []

        def group(a):
            return a.groupby("symbol", observed=True).volume.median()

        for name, x in [("Строки", d), ("Типы", typed)]:
            x.to_parquet(p)
            rows.append(
                [
                    name,
                    p.stat().st_size / 1e6,
                    x.memory_usage(deep=True).sum() / 1e6,
                    measure(lambda: group(x))[0],
                ]
            )
        table(
            "1_7",
            pd.DataFrame(rows, columns=["Схема", "Файл, МБ", "RAM, МБ", "Группа, мс"]),
        )
        plt.bar(
            ["Файл", "RAM", "Группировка"],
            np.array(rows[1][1:]) / np.array(rows[0][1:]) * 100,
        )
        plt.axhline(100, color="coral")
        fig(
            "1p7",
            "После типизации, % от исходного",
            "Категории заменяют повторяющиеся строки кодами. Дата занимает фиксированную ширину.",
            "",
            "%",
        )
        d.to_parquet(p)
        l = pl.read_parquet(p)
        ref = pd.DataFrame({"symbol": d.symbol.unique(), "quote": "USDT"})
        r = pl.from_pandas(ref)

        def ag(a):
            return a.group_by("symbol").agg(pl.col("volume").median())

        rows = []
        for name, fn, other in [
            ("Чтение", lambda: pd.read_parquet(p), lambda: pl.read_parquet(p)),
            (
                "Объём > 0",
                lambda: d[d.volume > 0],
                lambda: l.filter(pl.col("volume") > 0),
            ),
            ("Медиана", lambda: group(d), lambda: ag(l)),
            (
                "Сортировка",
                lambda: group(d).sort_values(),
                lambda: ag(l).sort("volume"),
            ),
            (
                "Соединение",
                lambda: d.merge(ref, on="symbol"),
                lambda: l.join(r, on="symbol"),
            ),
        ]:
            rows.append([name, *measure(fn), *measure(other)])
        rows.append(["Lazy", None, None, *measure(lambda: ag(l.lazy()).collect())])
        a = pd.DataFrame(rows, columns=["Операция", "pd мс", "pd МБ", "pl мс", "pl МБ"])
        table("1_8", a)
        a.set_index("Операция")[["pd мс", "pl мс"]].plot.bar(rot=15)
        fig(
            "1p8",
            "Сравнение библиотек",
            f'На {sum(a["pl мс"]<a["pd мс"])} из пяти общих операций Polars быстрее. Память указана как пик RSS процесса.',
            "",
            "мс",
        )


if __name__ == "__main__":
    run()
