from src.config import *
import numpy as np, pandas as pd, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update(
    {
        "figure.figsize": (9, 3.8),
        "axes.titleweight": "bold",
        "axes.titlecolor": "#133750",
        "axes.prop_cycle": matplotlib.cycler(
            color=[
                "#007878",
                "#d66032",
                "#4353a5",
                "#aa4b79",
                "#b89720",
                "#37a07d",
                "#6d598c",
            ]
        ),
    }
)
root = Path("reports")
root.mkdir(exist_ok=True)
Path("plots").mkdir(exist_ok=True)


def table(key, d):
    if not isinstance(d, pd.DataFrame):
        d = pd.DataFrame(d)
    d.to_csv(root / (key + ".csv"), index=False)
    print(key, d.round(5).to_string(index=False, max_rows=12))


def fig(key, title, note, x="", y=""):
    if x:
        plt.xlabel(x)
    if y:
        plt.ylabel(y)
    plt.gcf().suptitle(title, fontsize=14, color="#133750", weight="bold")
    plt.tight_layout()
    plt.savefig("plots/" + key + ".png", dpi=135, bbox_inches="tight")
    plt.close()
    (root / (key + ".txt")).write_text(note)
    print(note)


def read(cols=None):
    return pd.read_parquet(CLEAN, columns=cols)


def heat(d, fmt=".0f"):
    a = d.to_numpy()
    plt.imshow(a, aspect="auto", cmap="YlGnBu")
    plt.colorbar()
    plt.xticks(range(len(d.columns)), d.columns, rotation=25, ha="right")
    plt.yticks(range(len(d)), d.index)
    for i, j in np.ndindex(a.shape):
        plt.text(
            j,
            i,
            format(a[i, j], fmt),
            ha="center",
            va="center",
            color="white" if a[i, j] > (np.nanmax(a) + np.nanmin(a)) / 2 else "#133750",
            fontsize=8,
        )
