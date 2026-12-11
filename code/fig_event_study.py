"""Event-study figure for Section 6: margin DiDs around the 2018 entry and the 2023 exit.

Reads the stored pipeline outputs that Table 4 (tables/eventnarrow.tex) is built from:
rev6_event_study_contemp.csv (medians, placebos) and rev9_event_study_means.csv (winsorised means).
No estimate is recomputed. Every plotted value is then checked against the table as printed."""
import os, re, sys, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f"{ROOT}/outputs"
med = pd.read_csv(f"{OUT}/rev6_event_study_contemp.csv")
mean = pd.read_csv(f"{OUT}/rev9_event_study_means.csv")
d = med.merge(mean[["event", "year", "raw_mean_DiD_pp", "raw_se_pp"]], on=["event", "year"], suffixes=("", "_mean"), validate="1:1")
d = d.rename(columns={"raw_DiD_pp": "median", "raw_se_pp": "median_se", "raw_mean_DiD_pp": "mean", "raw_se_pp_mean": "mean_se", "placebo_1_5M_pp": "pl15", "placebo_2M_pp": "pl20"})
COLS = ["median", "median_se", "pl15", "pl20", "mean", "mean_se"]

# ---- check against Table 4 as printed ----
num = lambda s: float(s.replace("+", ""))
def cell(s):
    m = re.match(r"\s*([+-]?\d+\.\d+)(?:\s*\((\d+\.\d+)\))?\s*$", s); return num(m.group(1)), (float(m.group(2)) if m.group(2) else float("nan"))
tab, event = [], None
for line in open(f"{ROOT}/paper/tables/eventnarrow.tex"):
    if "multicolumn" in line: event = "2018 entry" if "2018 entry" in line else "2023 exit"; continue
    p = [x.strip() for x in line.rstrip().rstrip("\\").split("&")]
    if len(p) == 8 and re.fullmatch(r"\d{4}", p[0]):
        (m_, ms), (a_, as_) = cell(p[2]), cell(p[6])
        tab.append(dict(event=event, year=int(p[0]), horizon=int(p[1]), median=m_, median_se=ms, pl15=num(p[3]), pl20=num(p[4]), mean=a_, mean_se=as_))
tab = pd.DataFrame(tab); assert len(tab) == 12 == len(d)
c = d.merge(tab, on=["event", "year", "horizon"], suffixes=("_plot", "_table"), validate="1:1")
bad = 0; rows = []
for _, r in c.iterrows():
    for k in COLS:
        a, b = r[f"{k}_plot"], r[f"{k}_table"]
        ok = (pd.isna(a) and pd.isna(b)) or (not pd.isna(a) and not pd.isna(b) and round(a, 2) == round(b, 2)); bad += not ok
        rows.append((r.event, r.horizon, k, "" if pd.isna(a) else f"{a:+.2f}", "" if pd.isna(b) else f"{b:+.2f}", "ok" if ok else "DIFFERS"))
cmp_ = pd.DataFrame(rows, columns=["event", "h", "series", "plotted", "table4", "match"])
wide = cmp_.assign(v=cmp_.plotted + " | " + cmp_.table4 + cmp_.match.map(lambda m: "" if m == "ok" else "  <-- DIFFERS")).pivot(index=["event", "h"], columns="series", values="v")[COLS]
print("plotted | Table 4 (blank = base year, no SE)"); print(wide.to_string()); print(f"\n{len(cmp_)} values compared, {bad} differ")
if bad: sys.exit("mismatch with Table 4: figure not written")

# ---- figure ----
# Sized for the printed width: \textwidth is 16 cm = 6.3 in and the figure is included at full width, so 12 pt here is 12 pt on the page.
Z = 1.96; OFF = 0.09; FS = 12
plt.rcParams.update({"font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(6.3, 4.9), sharey=True)
for ax, (ev, title) in zip(axes, (("2018 entry", "2018 entry\n(onto revenue tax)"), ("2023 exit", "2023 exit\n(onto profit tax)"))):
    g = d[d.event == ev].sort_values("horizon"); x = g.horizon.values
    ax.axhline(0, color="k", lw=0.8); ax.axvline(0.5, color="k", ls="--", lw=1)
    ax.plot(x, g.pl15, color="0.55", lw=1.0, ls="-", label="Placebo at €1.5M (median)")
    ax.plot(x, g.pl20, color="0.55", lw=1.0, ls=":", label="Placebo at €2M (median)")
    ax.errorbar(x - OFF, g["median"], yerr=Z * g.median_se.fillna(0), fmt="o-", color="k", ms=5, lw=1.2, elinewidth=1.1, capsize=2.5, label="Median, 95% CI")
    ax.errorbar(x + OFF, g["mean"], yerr=Z * g.mean_se.fillna(0), fmt="s--", color="0.25", mfc="white", ms=5, lw=1.0, elinewidth=1.0, capsize=2.5, label="Mean (winsorised at ±1), 95% CI")
    ax.set_title(title, fontsize=FS); ax.set_xlabel("Event time (base year = 0)"); ax.set_xticks(x); ax.set_xticklabels([f"{h:+d}" if h else "0" for h in x])
axes[0].set_ylabel("DiD in pre-tax margin\n(percentage points)")
h, l = axes[0].get_legend_handles_labels(); order = [2, 3, 0, 1]
fig.legend([h[i] for i in order], [l[i] for i in order], loc="lower center", ncol=2, frameon=False, columnspacing=1.0, handlelength=1.6, handletextpad=0.5, borderaxespad=0.2)
fig.tight_layout(rect=(0, 0.14, 1, 1))
for p in (f"{OUT}/event_study_margins.pdf", f"{ROOT}/paper/figures/event_study_margins.pdf"): fig.savefig(p)
fig.savefig(f"{OUT}/event_study_margins_preview.png", dpi=200); print("saved")
