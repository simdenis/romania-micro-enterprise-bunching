"""Figure: distribution of the difference-in-bunching statistic at the 74 placebo locations, with the 15 notch estimates marked."""
import os, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pl = pd.read_csv(f"{ROOT}/outputs/rev_placebo_locations.csv"); d = pd.read_csv(f"{ROOT}/outputs/diff_in_bunching.csv")
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.hist(pl.b, bins=np.arange(-0.5, 0.55, 0.05), color="#9bb3cc", edgecolor="white", label=f"{len(pl)} placebo locations")
ymax = ax.get_ylim()[1]
for _, r in d.iterrows():
    ye = "micro" not in r.notch
    ax.axvline(r.b_diff, color="#C44E52" if not ye else "#55A868", lw=1.2, ls="-" if not ye else "--", alpha=0.9)
    lab = r.notch.split(":")[0] + ("" if not ye else " y/e")
    ax.text(r.b_diff, ymax * (0.96 - 0.06 * (list(d.index).index(_) % 5)), lab, rotation=90, fontsize=7, ha="right", va="top", color="#C44E52" if not ye else "#55A868")
ax.axvline(pl.b.abs().max(), color="k", lw=0.8, ls=":"); ax.axvline(-pl.b.abs().max(), color="k", lw=0.8, ls=":")
ax.text(pl.b.abs().max(), ymax * 0.5, f" placebo max |b| = {pl.b.abs().max():.2f}", fontsize=8, va="center")
ax.set_xlabel("difference-in-bunching statistic $b$"); ax.set_ylabel("placebo locations")
ax.plot([], [], color="#C44E52", lw=1.2, label="in-year notches (12)"); ax.plot([], [], color="#55A868", lw=1.2, ls="--", label="year-end and announced notches (3)")
ax.legend(loc="center", bbox_to_anchor=(0.80, 0.55), fontsize=8, frameon=False); ax.set_xlim(-0.6, 3.2)
fig.tight_layout(); fig.savefig(f"{ROOT}/outputs/placebo_hist.png", dpi=150); fig.savefig(f"{ROOT}/paper/figures/placebo_hist.png", dpi=150); print("placebo_hist.png written")
