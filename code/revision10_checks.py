"""Tenth round: exclusion-distance sweep. Re-estimate every notch with the admissibility rule at 25, 35, 50 and 75 percent
(a control year is admissible if no known notch lies within that distance of the matched location). Reports b, m, the
excess as a share of the window, and the control set at each cutoff; blank where no control survives."""
import os, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f"{ROOT}/outputs"
src = open(f"{ROOT}/code/diff_in_bunching.py").read().split("rows = []")[0]; exec(compile(src, "dib", "exec"))
rows = []
for cut in (0.25, 0.35, 0.50, 0.75):
    for label, y, loc in TARGETS:
        q = quantile_of(y, loc)
        ctr = [c for c in range(2014, 2026) if c != y and all(abs(n / value_at(c, q) - 1) > cut for n in notches(c))]
        r = dict(cutoff_pct=int(round(100 * cut)), notch=label, year=y, n_controls=len(ctr), controls=",".join(map(str, ctr)))
        if ctr:
            b, m, st, sc, ct, ccs = estimate(y, loc, ctr)
            r.update(b=round(b, 3), m=round(m, 3), excess_pct_of_window=round(100 * (st[15:20] - sc[15:20]).sum(), 2))
        else:
            r.update(b=np.nan, m=np.nan, excess_pct_of_window=np.nan)
        rows.append(r)
S = pd.DataFrame(rows); pd.set_option("display.width", 250)
print(S.pivot(index="notch", columns="cutoff_pct", values="b").to_string()); print(S.pivot(index="notch", columns="cutoff_pct", values="n_controls").to_string())
base = S[S.cutoff_pct == 25].set_index("notch").b
for cut in (35, 50, 75):
    d = (S[S.cutoff_pct == cut].set_index("notch").b - base).dropna()
    late = d[[n for n in d.index if n[:4] >= "2017" and "micro" in n]]
    print(f"cutoff {cut}%: largest |change| in b {d.abs().max():.3f} ({d.abs().idxmax()}); among in-year notches from 2017 on {late.abs().max():.3f}; notches without controls: {[n for n in base.index if n not in d.index]}")
S.to_csv(f"{OUT}/rev10_exclusion_sweep.csv", index=False)
