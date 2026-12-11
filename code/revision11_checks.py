"""Eleventh round (margin-design and count-based diagnostics).
A. Legal-eligibility first stage for the margin design: a firm is eligible for the micro regime in year y if its revenue in
   y-1 is below the ceiling for y at the end-(y-1) rate. Eligible shares by band and year, first stage on eligibility, and
   the per-switch effect (margin DiD / eligibility first stage); the inferred micro share among legally ineligible firms is
   the classifier's false-positive rate. Both control bands, (1.0,1.2] and (1.2,1.5] x EUR 1M.
B. Attrition: survival of the base-year bands by year, DiD on the unbalanced panel (whoever files in each year), and Lee
   (2009) trimming bounds on the mean-margin DiD where survival differs between bands.
C. Origin of the firms 0-20% below each in-year notch: position in t-1 (no statement or zero revenue; from above the
   location; already in the band; from below) and survival into t+1, against the same quantile band in the control years
   (2014 excluded on both sides: no 2013 statements).
D. The 2015 year-end spike by 2014 headcount (the 2016 rate, and so the break-even margin, depended on headcount) and the
   Article 53 check: share of spike firms whose net turnover is below the ceiling value.
"""
import os, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f"{ROOT}/outputs"
src = open(f"{ROOT}/code/diff_in_bunching.py").read().split("rows = []")[0]; exec(compile(src, "dib", "exec"))
pd.set_option("display.width", 260)
pp = pd.read_parquet(f"{ROOT}/data/statements_2014_2025.parquet", columns=["year", "cui", "revenue", "turnover", "pretax", "employees"]).drop_duplicates(["year", "cui"])
reg = pd.read_parquet(f"{ROOT}/data/regime_inferred.parquet")[["year", "cui", "regime"]]
pp = pp.merge(reg, on=["year", "cui"], how="left"); pp["micro"] = pp.regime.isin(["micro", "micro_loss"])
pp = pp[pp.revenue > 0].copy(); pp["margin"] = (pp.pretax / pp.revenue).clip(-1, 1); pp["rev_eur"] = pp.revenue / pp.year.map(lambda y: fx[y])
lag = pp[["year", "cui", "revenue"]].rename(columns={"revenue": "rev_lag"}); lag["year"] = lag.year + 1
pp = pp.merge(lag, on=["year", "cui"], how="left")
# legal eligibility for the micro regime in year y: revenue in y-1 below the ceiling for y at the end-(y-1) rate (year-end test)
pp["eligible"] = pp.rev_lag < pp.year.map(lambda y: MICRO.get(y, np.nan) * fx[y - 1])
def controls_for(y, q): return [c for c in range(2014, 2026) if c != y and all(abs(n / value_at(c, q) - 1) > 0.25 for n in notches(c))]


# ---------- A + B. bands, eligibility first stage, attrition ----------
def bands(base, cut, lo_t=0.8, hi_t=1.0, lo_c=1.0, hi_c=1.2):
    a = pp[pp.year.isin([base - 1, base])].groupby("cui").agg(rev_eur=("rev_eur", "mean"), n=("year", "size")); a = a[a.n == 2].rev_eur
    return set(a[(a > lo_t * cut) & (a <= hi_t * cut)].index), set(a[(a > lo_c * cut) & (a <= hi_c * cut)].index)


def design_rows(lab_, base, years, lo_c, hi_c):
    T0, C0 = bands(base, 1e6, lo_c=lo_c, hi_c=hi_c)
    d = pp[pp.year.isin(years) & pp.cui.isin(T0 | C0)].copy(); d["T"] = d.cui.isin(T0)
    cnt = d.groupby("cui").year.nunique(); bal = set(cnt[cnt == len(years)].index); db = d[d.cui.isin(bal)]
    stats = {}
    for y in years:
        r = {}
        for grp, sel in (("T", True), ("C", False)):
            s = db[(db.year == y) & (db["T"] == sel)]; s_all = d[(d.year == y) & (d["T"] == sel)]
            r[f"eligible_{grp}"] = 100 * s.eligible.mean(); r[f"inferred_micro_{grp}"] = 100 * s.micro.mean()
            r[f"inferred_micro_among_ineligible_{grp}"] = 100 * s[~s.eligible].micro.mean() if (~s.eligible).sum() else np.nan
            r[f"survival_{grp}"] = 100 * len(s_all) / (len(T0) if sel else len(C0))
            r[f"mean_margin_unbal_{grp}"] = 100 * s_all.margin.mean(); r[f"median_margin_unbal_{grp}"] = 100 * s_all.margin.median()
            r[f"mean_margin_bal_{grp}"] = 100 * s.margin.mean(); r[f"median_margin_bal_{grp}"] = 100 * s.margin.median()
        stats[y] = r
    b0 = stats[base]; out = []
    for y in years:
        r = dict(stats[y]); r.update(design=lab_, year=y, horizon=y - base)
        dd = lambda k: (r[f"{k}_T"] - b0[f"{k}_T"]) - (r[f"{k}_C"] - b0[f"{k}_C"])
        r["fs_legal_pp"] = dd("eligible"); r["fs_inferred_pp"] = dd("inferred_micro")
        r["did_median_bal"] = dd("median_margin_bal"); r["did_mean_bal"] = dd("mean_margin_bal")
        r["did_median_unbal"] = dd("median_margin_unbal"); r["did_mean_unbal"] = dd("mean_margin_unbal")
        post = y > base
        r["per_switch_legal_median"] = 100 * r["did_median_bal"] / r["fs_legal_pp"] if (post and abs(r["fs_legal_pp"]) > 5) else np.nan
        r["per_switch_legal_mean"] = 100 * r["did_mean_bal"] / r["fs_legal_pp"] if (post and abs(r["fs_legal_pp"]) > 5) else np.nan
        # two pre-period adjustments that bracket the estimate (DiDs are normalised to zero in the base year):
        # (i) re-basing to the pre-period mean: subtract the mean of the pre-period DiDs (treats the base year as a dip or a peak
        #     induced by assigning bands on base-year revenue); (ii) linear trend: fit DiD on horizon over the pre-period and the
        #     base year, and subtract the extrapolated trend at each post horizon.
        pre = [yy for yy in years if yy < base]
        pre_med = {yy: (stats[yy]["median_margin_bal_T"] - b0["median_margin_bal_T"]) - (stats[yy]["median_margin_bal_C"] - b0["median_margin_bal_C"]) for yy in pre}
        pre_mean = {yy: (stats[yy]["mean_margin_bal_T"] - b0["mean_margin_bal_T"]) - (stats[yy]["mean_margin_bal_C"] - b0["mean_margin_bal_C"]) for yy in pre}
        r["pre_mean_did_median"] = np.mean(list(pre_med.values())); r["pre_mean_did_mean"] = np.mean(list(pre_mean.values()))
        hs = np.array([yy - base for yy in pre] + [0.0]); slope_mean = np.polyfit(hs, np.array(list(pre_mean.values()) + [0.0]), 1)[0]; slope_med = np.polyfit(hs, np.array(list(pre_med.values()) + [0.0]), 1)[0]
        r["pre_slope_mean"] = slope_mean; r["pre_slope_median"] = slope_med
        r["did_median_rebased"] = r["did_median_bal"] - r["pre_mean_did_median"] if post else np.nan
        r["did_mean_rebased"] = r["did_mean_bal"] - r["pre_mean_did_mean"] if post else np.nan
        r["did_mean_lintrend"] = r["did_mean_bal"] - slope_mean * (y - base) if post else np.nan
        r["did_median_lintrend"] = r["did_median_bal"] - slope_med * (y - base) if post else np.nan
        r["per_switch_rebased_mean"] = 100 * r["did_mean_rebased"] / r["fs_legal_pp"] if (post and abs(r["fs_legal_pp"]) > 5) else np.nan
        r["per_switch_lintrend_mean"] = 100 * r["did_mean_lintrend"] / r["fs_legal_pp"] if (post and abs(r["fs_legal_pp"]) > 5) else np.nan
        # Lee bounds on the unbalanced mean-margin DiD: trim the band with higher survival (relative to the base cohort)
        sT, sC = r["survival_T"] / 100, r["survival_C"] / 100
        if y != base:
            yt = d[(d.year == y) & d["T"]].margin.sort_values().to_numpy(); yc = d[(d.year == y) & ~d["T"]].margin.sort_values().to_numpy()
            if sT >= sC:
                p = (sT - sC) / sT; k = int(np.floor(p * len(yt))); lo_m, hi_m = yt[: len(yt) - k].mean(), yt[k:].mean()
                a_, b_ = [(100 * m_ - b0["mean_margin_unbal_T"]) - (r["mean_margin_unbal_C"] - b0["mean_margin_unbal_C"]) for m_ in (lo_m, hi_m)]
            else:
                p = (sC - sT) / sC; k = int(np.floor(p * len(yc))); lo_m, hi_m = yc[: len(yc) - k].mean(), yc[k:].mean()
                a_, b_ = [(r["mean_margin_unbal_T"] - b0["mean_margin_unbal_T"]) - (100 * m_ - b0["mean_margin_unbal_C"]) for m_ in (lo_m, hi_m)]
            r["lee_trim_pct"] = 100 * p; r["lee_lower"], r["lee_upper"] = min(a_, b_), max(a_, b_)
        else:
            r["lee_trim_pct"] = 0.0; r["lee_lower"] = r["lee_upper"] = 0.0
        r["nT_base"], r["nC_base"], r["nT_bal"], r["nC_bal"] = len(T0), len(C0), int(db[db["T"]].cui.nunique()), int(db[~db["T"]].cui.nunique())
        out.append(r)
    return out


rowsB = []
for lab0, base, years in (("2018 entry", 2017, list(range(2015, 2021))), ("2023 exit", 2022, list(range(2020, 2026)))):
    for cl, lo_c, hi_c in (("", 1.0, 1.2), (", wide control", 1.2, 1.5)):
        rowsB += design_rows(lab0 + cl, base, years, lo_c, hi_c)
B = pd.DataFrame(rowsB).round(2)
cols = ["design", "year", "horizon", "eligible_T", "eligible_C", "inferred_micro_T", "inferred_micro_C", "inferred_micro_among_ineligible_T", "inferred_micro_among_ineligible_C", "fs_legal_pp", "fs_inferred_pp",
        "did_median_bal", "did_mean_bal", "per_switch_legal_median", "per_switch_legal_mean", "survival_T", "survival_C", "did_median_unbal", "did_mean_unbal", "lee_trim_pct", "lee_lower", "lee_upper",
        "pre_mean_did_median", "pre_mean_did_mean", "pre_slope_mean", "pre_slope_median", "did_median_rebased", "did_mean_rebased", "did_mean_lintrend", "did_median_lintrend", "per_switch_rebased_mean", "per_switch_lintrend_mean", "mean_margin_bal_T", "median_margin_bal_T", "nT_base", "nC_base", "nT_bal", "nC_bal"]
B = B[cols]; print("A/B. Legal first stage, attrition, unbalanced DiD and Lee bounds:\n" + B.to_string(index=False)); B.to_csv(f"{OUT}/rev11_firststage_legal_attrition.csv", index=False)

# ---------- C. origin of firms 0-20% below each notch (count-based surplus by source) ----------
# Each firm in the region [0.8L, L) of year t is classified by its t-1 position: new firm (registered in t-1 or t, no t-1
# statement), no t-1 statement but older firm (coverage gap or dormant), from above L, already in the band, from below 0.8L.
# The counterfactual count per source is the control years' share of all positive-revenue firms in the same-quantile band
# and source, times N_t, as in the count-based estimator; surplus = treated count minus counterfactual.
regd = pd.read_parquet(f"{ROOT}/data/onrc_firms.parquet", columns=["cui", "reg_date"]).drop_duplicates("cui").set_index("cui").reg_date.dt.year
nxt = pp[["year", "cui", "revenue"]].rename(columns={"revenue": "rev_next"}); nxt["year"] = nxt.year - 1
pn = pp[["year", "cui", "revenue", "rev_lag"]].merge(nxt, on=["year", "cui"], how="left"); pn["reg_year"] = pn.cui.map(regd)
N = {y: len(rev[y]) for y in rev}
SRC = ["new_firm", "no_prior_statement", "from_above", "in_band", "from_below"]
def origin_counts(y, loc):
    d = pn[(pn.year == y) & (pn.revenue >= 0.8 * loc) & (pn.revenue < loc)]; rl = d.rev_lag
    cat = np.select([rl.isna() & (d.reg_year >= y - 1), rl.isna(), rl >= loc, rl >= 0.8 * loc], SRC[:4], default="from_below")
    c = pd.Series(cat).value_counts().reindex(SRC).fillna(0); c["total"] = len(d); c["survive_next"] = d.rev_next.notna().mean() if y < 2025 else np.nan
    return c
rows = []
for label, y, loc in [(l, y, loc) for l, y, loc in TARGETS if "micro" in l and y >= 2015]:
    q = quantile_of(y, loc); ctr = [c for c in controls_for(y, q) if c >= 2015]
    t = origin_counts(y, loc); cf = pd.DataFrame([origin_counts(c, value_at(c, q)) / N[c] * N[y] for c in ctr]); cfm = cf.mean()
    r = dict(notch=label, year=y, controls=",".join(map(str, ctr)), n_region=int(t["total"]), cf_region=round(cfm["total"]))
    for k in SRC + ["total"]:
        r[f"treated_{k}"] = int(t[k]); r[f"cf_{k}"] = round(cfm[k], 1); r[f"surplus_{k}"] = round(t[k] - cfm[k], 1)
        r[f"share_{k}_treated"] = round(100 * t[k] / t["total"], 1); r[f"share_{k}_control"] = round(100 * cfm[k] / cfm["total"], 1)
    r["survive_treated"] = round(100 * t["survive_next"], 1) if not pd.isna(t["survive_next"]) else np.nan
    sv = [origin_counts(c, value_at(c, q))["survive_next"] for c in ctr if c < 2025]; r["survive_control"] = round(100 * np.mean(sv), 1)
    rows.append(r)
Cc = pd.DataFrame(rows); print("\nC. Count-based surplus 0-20% below the notch by t-1 source (firms):\n" + Cc[["notch", "n_region", "cf_region"] + [f"surplus_{k}" for k in SRC + ["total"]] + ["survive_treated", "survive_control"]].to_string(index=False))
print(Cc[["notch"] + [f"share_{k}_treated" for k in SRC] + [f"share_{k}_control" for k in SRC]].to_string(index=False)); Cc.to_csv(f"{OUT}/rev11_surplus_origin.csv", index=False)

# ---------- C2. the same decomposition at placebo locations (1.5x and 2x the ceiling) ----------
rows = []
for y in range(2015, 2026):
    for mult in (1.5, 2.0):
        loc = MICRO[y] * fx[y - 1] * mult
        if any(abs(n / loc - 1) <= 0.25 for n in notches(y)): continue
        q = quantile_of(y, loc); ctr = [c for c in controls_for(y, q) if c >= 2015]
        if len(ctr) < 3: continue
        t = origin_counts(y, loc); cf = pd.DataFrame([origin_counts(c, value_at(c, q)) / N[c] * N[y] for c in ctr]); cfm = cf.mean()
        r = dict(year=y, mult=mult, location=round(loc), controls=",".join(map(str, ctr)), n_region=int(t["total"]), cf_region=round(cfm["total"]))
        for k in SRC + ["total"]: r[f"surplus_{k}"] = round(t[k] - cfm[k], 1)
        r["surplus_total_pct"] = round(100 * (t["total"] - cfm["total"]) / cfm["total"], 1); r["surplus_from_below_pct"] = round(100 * (t["from_below"] - cfm["from_below"]) / cfm["total"], 1)
        rows.append(r)
P = pd.DataFrame(rows); print("\nC2. Placebo decomposition at 1.5x and 2x the ceiling (surplus in firms, and as % of the counterfactual region):\n" + P.to_string(index=False)); P.to_csv(f"{OUT}/rev11_surplus_origin_placebo.csv", index=False)
# the notch-year figures on the same scale, for comparison
Cc["surplus_total_pct"] = (100 * Cc.surplus_total / Cc.cf_region).round(1); Cc["surplus_from_below_pct"] = (100 * Cc.surplus_from_below / Cc.cf_region).round(1); Cc.to_csv(f"{OUT}/rev11_surplus_origin.csv", index=False)
print(Cc[["notch", "surplus_total_pct", "surplus_from_below_pct"]].to_string(index=False))

# ---------- D. 2015 year-end spike by 2014 headcount; Article 53 check ----------
L = 100e3 * fx[2015]; q = quantile_of(2015, L)
BE = {"0": 18.75, "1": 12.5, "2+": 6.25}      # 2016 rates 3% / 2% / 1% against a 16% profit tax
rows = []
for y in (2014, 2015):
    Ly = L if y == 2015 else value_at(y, q); e = pp[pp.year == y].copy()
    prev_emp = pp[pp.year == y - 1].set_index("cui").employees.fillna(0) if y == 2015 else None
    for band, lo, hi in (("5-0% below", 0.95, 1.0), ("0-3% above", 1.0, 1.03), ("3-10% above", 1.03, 1.10)):
        x = e[(e.revenue >= lo * Ly) & (e.revenue < hi * Ly)].copy()
        x["emp_prev"] = x.cui.map(prev_emp) if y == 2015 else np.nan
        x["grp"] = np.select([x.emp_prev == 0, x.emp_prev == 1, x.emp_prev >= 2], ["0", "1", "2+"], default="no 2014 statement")
        r = dict(year=y, band=band, location=round(Ly), n=len(x), turnover_below_location_pct=100 * (x.turnover < Ly).mean(), turnover_blank_pct=100 * x.turnover.isna().mean(),
                 turnover_below_97pct=100 * (x.turnover < 0.97 * Ly).mean())
        if y == 2015:
            for g in ("0", "1", "2+", "no 2014 statement"):
                xg = x[x.grp == g]; r[f"n_emp{g}"] = len(xg); r[f"share_emp{g}"] = 100 * len(xg) / len(x)
                if g in BE: r[f"below_breakeven_emp{g}"] = 100 * (xg.margin < BE[g] / 100).mean() if len(xg) else np.nan
            r["below_own_breakeven_pct"] = 100 * np.mean([m < BE[g] / 100 for m, g in zip(x.margin, x.grp) if g in BE]) if len(x) else np.nan
            r["below_6_25_pct"] = 100 * (x.margin < 0.0625).mean()
        rows.append(r)
D = pd.DataFrame(rows).round(1); print("\nD. 2015 year-end spike: headcount groups (2014) and turnover below the location:\n" + D.to_string(index=False)); D.to_csv(f"{OUT}/rev11_yearend2015_headcount.csv", index=False)
