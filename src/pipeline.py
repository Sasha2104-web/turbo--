import argparse, logging, json, time
import pandas as pd
from src.cleaning import *


def process(f, limit=None):
    raw = pl.read_parquet(f, n_rows=limit)
    d = normalize(raw, f.stem)
    journal = []
    missing = d.null_count().with_columns(
        pl.lit(f.stem).alias("symbol"), pl.lit(len(d)).alias("rows")
    )

    def step(label, fn, changed=False):
        nonlocal d
        n = len(d)
        d = fn(d)
        journal.append([f.name, label, n, len(d), len(d) if changed else 0, n - len(d)])

    step("Типы и имена", lambda x: x, True)
    step("Пропуски", lambda x: x.drop_nulls())
    step("Границы", valid)
    step("Дубликаты по ключу", unique)
    step("Сборка часов", hourly, True)
    return d, journal, missing


def run(path=Path("data/raw"), output=CLEAN, mode="full", wait=False):
    mid = Path("data/interim")
    mid.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(path.glob("*.parquet")) if path.is_dir() else [path]
    if wait:
        files = [
            path / name
            for name, _ in json.loads(Path("data/manifest.json").read_text())
        ]
    if not files:
        raise FileNotFoundError(path)
    logs = []
    miss = []
    parts = []
    left = 200000
    sample = []
    size = 0
    for i, f in enumerate(files):
        if wait:
            for _ in range(900):
                if f.exists():
                    break
                time.sleep(2)
        size += f.stat().st_size
        d, j, m = process(f, left if mode == "debug" else None)
        if left:
            s = pl.scan_parquet(f).head(left).collect()
            sample.append(s.with_columns(pl.lit(f.stem).alias("symbol")))
            left -= len(s)
        part = mid / (f.stem + ".parquet")
        d.write_parquet(part)
        parts.append(str(part))
        logs += j
        miss.append(m)
        print(i + 1, f.name, len(d), flush=True)
        if mode == "debug" and not left:
            break
    pl.concat(sample).write_parquet(mid / "sample.parquet")
    pl.concat(miss).write_csv(mid / "missing.csv")
    pl.scan_parquet(sorted(parts)).sink_parquet(output)
    a = pd.DataFrame(
        logs, columns=["Файл", "Этап", "Вход", "Выход", "Изменено", "Убыло"]
    )
    a.to_csv(mid / "journal.csv", index=False)
    (mid / "source.json").write_text(
        json.dumps(dict(path=str(path), mode=mode, bytes=size))
    )
    return a.groupby("Этап", sort=False).sum(numeric_only=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=Path("data/raw"))
    p.add_argument("--output", type=Path, default=CLEAN)
    p.add_argument("--mode", choices=["full", "debug"], default="full")
    p.add_argument("--wait", action="store_true")
    args = p.parse_args()
    try:
        print(run(args.input, args.output, args.mode, args.wait))
    except Exception:
        logging.basicConfig(filename="pipeline.log")
        logging.exception("Ошибка чтения или обработки")
        raise
