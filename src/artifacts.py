"""Rebuild the Lab 1 evidence from a full pipeline run."""

from pathlib import Path
import hashlib, json, shutil
import polars as pl
import pandas as pd
from src.config import CLEAN
from src.results import plt


def build():
    dest = Path("docs/lab1")
    dest.mkdir(parents=True, exist_ok=True)
    mid = Path("data/interim")
    journal = pd.read_csv(mid / "journal.csv")
    files = json.loads(Path("docs/manifest.json").read_text())
    assert set(journal["Файл"]) == {
        f for f, _ in files
    }, "Нужен полный запуск src.pipeline"

    def save(name, frame):
        frame.to_csv(
            dest / name, index=False, encoding="utf-8-sig", sep=";", decimal=","
        )

    save("journal.csv", journal)
    save("missing_fields.csv", pd.read_csv(mid / "missing.csv"))
    summary = journal.groupby("Этап", sort=False).sum(numeric_only=True).reset_index()
    save("before_after.csv", summary)
    d = pl.read_parquet(
        CLEAN, columns=["symbol", "time", "volume", "minutes", "spread"]
    ).sort("symbol", "time")
    d = d.with_columns(pl.col("time").shift(1).over("symbol").alias("previous"))
    d = d.with_columns(
        ((pl.col("time") - pl.col("previous")).dt.total_hours() - 1).alias("lost")
    )
    assert d["lost"].min() >= 0 and d["minutes"].sum() == int(summary.iloc[0]["Вход"])
    gaps = d.filter(pl.col("lost") > 0)
    save("gaps.csv", gaps.select("symbol", "previous", "time", "lost").to_pandas())
    markets = (
        d.group_by("symbol")
        .agg(
            pl.len().alias("hours"),
            pl.col("minutes").sum().alias("minutes"),
            (pl.col("minutes") < 60).sum().alias("partial_hours"),
            (pl.col("volume") == 0).sum().alias("zero_volume"),
            (pl.col("lost") > 0).sum().alias("breaks"),
            pl.col("lost").sum().alias("absent_hours"),
            pl.col("spread").max().alias("max_spread_bp"),
        )
        .sort(["absent_hours", "symbol"], descending=[True, False])
        .to_pandas()
    )
    save("markets.csv", markets)
    assert (
        markets.minutes.sum() == d["minutes"].sum()
        and markets.absent_hours.sum() == gaps["lost"].sum()
    )
    stats = dict(
        markets=len(markets),
        minutes=int(d["minutes"].sum()),
        hours=len(d),
        partial_hours=int(markets.partial_hours.sum()),
        breaks=len(gaps),
        absent_hours=int(gaps["lost"].sum()),
        zero_volume=int(markets.zero_volume.sum()),
        forecast_rows=len(d) - len(gaps) - len(markets),
    )
    (dest / "quality.json").write_text(json.dumps(stats, indent=2))
    fig, ax = plt.subplots(figsize=(9, 4))
    a = markets.head(10).iloc[::-1]
    bars = ax.barh(a.symbol, a.absent_hours, color="#087872")
    ax.bar_label(bars, padding=3)
    ax.set_xlim(0, a.absent_hours.max() * 1.14)
    ax.set_xlabel("Полностью отсутствующие часы внутри периода наблюдения")
    ax.set_title("Десять пар с наибольшим числом пропущенных часов")
    fig.tight_layout()
    fig.savefig(dest / "coverage.png", dpi=140)
    plt.close(fig)
    for i in [6, 7, 8]:
        save(f"table_{i}.csv", pd.read_csv(f"reports/1_{i}.csv"))
        shutil.copyfile(f"plots/1p{i}.png", dest / f"figure_{i}.png")
    names = sorted(p for p in dest.iterdir() if p.suffix in {".csv", ".json", ".png"})
    (dest / "SHA256SUMS").write_text(
        "".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in names
        )
    )
    return markets


if __name__ == "__main__":
    print(build().head(10).to_string(index=False))
