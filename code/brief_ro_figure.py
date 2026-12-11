"""Romanian-language version of the lei-tracking figure (paper Figure 1) for paper/brief_ro.

Same data, bins and lines as section B of scripts/checks_round2.py; only labels and number formatting differ.
Output: paper/brief_ro/lei_tracking_1M_2018_2022_ro.png
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fx = pd.read_csv(f"{ROOT}/data/bnr_eur_yearend.csv").set_index("year")["eur_ron"]
p = pd.read_parquet(f"{ROOT}/data/statements_2014_2025.parquet", columns=["year", "revenue"])


def ro_int(v):
    return f"{v:,.0f}".replace(",", ".")


fig, axes = plt.subplots(5, 1, figsize=(11, 15), sharex=True)
bw = 10_000
edges = np.arange(4_300_000, 5_300_000 + bw, bw)
centers = edges[:-1] + bw / 2
for ax, y in zip(axes, range(2018, 2023)):
    d = p[(p.year == y) & (p.revenue > 0)]["revenue"].values
    c, _ = np.histogram(d[(d >= edges[0]) & (d < edges[-1])], bins=edges)
    t_prev, t_cur = 1_000_000 * fx[y - 1], 1_000_000 * fx[y]
    ax.bar(centers / 1e6, c, width=bw / 1e6 * 0.9, color="#4C72B0")
    ax.axvline(t_prev / 1e6, color="k", ls="--", lw=1.2,
               label=f"plafonul la cursul de la sfârșitul anului anterior = {ro_int(t_prev)} lei")
    ax.axvline(t_cur / 1e6, color="#C44E52", ls=":", lw=1.5,
               label=f"plafonul la cursul de la sfârșitul anului curent = {ro_int(t_cur)} lei")
    ax.set_title(f"{y}", loc="left", fontsize=11)
    ax.set_ylim(0, c.max() * 1.4)
    ax.legend(fontsize=9, loc="upper left", framealpha=0.95)
    ax.set_ylabel("număr de firme")
axes[-1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
axes[-1].set_xlabel("venituri totale, milioane lei (intervale de 10.000 lei)")
fig.tight_layout()
fig.savefig(f"{ROOT}/paper/brief_ro/lei_tracking_1M_2018_2022_ro.png", dpi=130)
