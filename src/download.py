"""Public Kaggle REST API. Never request the whole archive."""

from pathlib import Path
import requests, json, re, zipfile, os
from urllib.parse import quote

base = "https://www.kaggle.com/api/v1/datasets/"
slug = "jorijnsmit/binance-full-history"


def catalog():
    token = ""
    while True:
        r = requests.get(
            base + "list/" + slug,
            params={"pageSize": 1000, "pageToken": token},
            timeout=90,
        )
        r.raise_for_status()
        d = r.json()
        yield from d.get("datasetFiles", d.get("files", []))
        token = d.get("nextPageToken")
        if not token:
            break


def select(files, budget=5_000_000_000):
    def rank(f):
        name = f["name"].upper().replace("-", "")
        return (
            not bool(re.search("1MIN|1M/|1M[._]", name)),
            not any(s in name for s in ("BTCUSDT", "ETHUSDT", "BNBUSDT")),
            "USDT" not in name,
            -int(f.get("totalBytes", 0)),
        )

    out = []
    for f in sorted(files, key=rank):
        n = int(f.get("totalBytes", 0))
        if 0 < n <= budget and re.search(
            r"\.(csv(\.gz)?|parquet|feather|pq)$", f["name"], re.I
        ):
            out.append((f["name"], n))
            budget -= n
    if budget > 50_000_000:
        raise ValueError(
            "Недостаточно подходящих файлов. Проверьте data/catalog.json и формат свечей"
        )
    return out


def main():
    raw = Path("data/raw")
    raw.mkdir(parents=True, exist_ok=True)
    files = list(catalog())
    Path("data/catalog.json").write_text(json.dumps(files))
    plan = (
        json.loads(Path("docs/manifest.json").read_text())
        if Path("docs/manifest.json").exists()
        else select(files)
    )
    Path("data/manifest.json").write_text(json.dumps(plan, indent=2))
    print(len(plan), sum(n for _, n in plan))
    for name, n in plan:
        dest = raw / name.replace("/", "__")
        if dest.exists():
            if dest.stat().st_size != n:
                raise ValueError(dest)
            continue
        tmp = Path("data/download.part")
        headers = {}
        if os.getenv("KAGGLE_API_TOKEN"):
            headers["Authorization"] = "Bearer " + os.environ["KAGGLE_API_TOKEN"]
        with requests.get(
            base + "download/" + slug + "/" + quote(name, safe=""),
            headers=headers,
            stream=True,
            timeout=180,
        ) as r:
            r.raise_for_status()
            with tmp.open("wb") as w:
                for block in r.iter_content(2**20):
                    w.write(block)
        if zipfile.is_zipfile(tmp):
            import shutil

            with (
                zipfile.ZipFile(tmp) as z,
                z.open(z.namelist()[0]) as stream,
                Path("data/unzip.part").open("wb") as w,
            ):
                shutil.copyfileobj(stream, w)
            Path("data/unzip.part").replace(tmp)
        if tmp.stat().st_size != n:
            raise ValueError(name)
        tmp.rename(dest)


if __name__ == "__main__":
    main()
