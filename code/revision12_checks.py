"""Twelfth round (exploratory, version 2): compliance cost versus option value for loss-making bunchers.

Test 1  Do loss-making bunchers become profitable? Treated: firms 0-5% below the in-year notch in t with a pre-tax margin <= 0
        in t-1. Comparisons: (a) loss firms 10-25% below the notch in t; (b) loss firms in the same quantile band of the
        loss-group distribution in the admissible control years. Outcomes at t+1 and t+2: filing, positive pre-tax profit,
        median margin. Bootstrap over firms, 500 draws.
Test 2  The 2023 opt-out. Micro-enterprises of 2022 (inference) below EUR 500,000 in 2022 and 2023, with an employee at
        end-2022, outside hospitality. Groups by margin pattern 2022-2024. Outcome: registered for the micro tax (IMP120) in
        the ANAF snapshots of 31 Aug 2023 and June 2024. Tax paid in 2023 by persistent-loss stayers. Robustness: drop
        consulting-type CAEN codes; single administrator; stayers vs leavers by size and age.
Test 3  Loss-group difference-in-bunching within subgroups: headcount in t-1 (0-1 vs 2+) and total assets in t-1 (below vs
        above the median of the window), each subgroup matched at its own quantile in the same control years, 2,000 draws.
Outputs: outputs/rev12_*.csv. Nothing in the paper is changed.
"""
import os, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f"{ROOT}/outputs"
src = open(f"{ROOT}/code/diff_in_bunching.py").read().split("rows = []")[0]; exec(compile(src, "dib", "exec"))
pd.set_option("display.width", 260); rs = np.random.default_rng(12)
MIN_CELL = 100
def rnd(x, d=1): return np.nan if pd.isna(x) else round(float(x), d)

cols = ["year", "cui", "revenue", "pretax", "tax", "employees", "caen", "fixed_assets", "current_assets", "prepaid_exp"]
raw = pd.read_parquet(f"{ROOT}/data/statements_2014_2025.parquet", columns=cols).drop_duplicates(["year", "cui"])
filers = {y: set(g.cui) for y, g in raw.groupby("year")}                       # any statement filed in the year
reg = pd.read_parquet(f"{ROOT}/data/regime_inferred.parquet")[["year", "cui", "regime"]]
pp = raw[raw.revenue > 0].merge(reg, on=["year", "cui"], how="left")
pp["micro"] = pp.regime.isin(["micro", "micro_loss"]); pp["margin"] = (pp.pretax / pp.revenue).clip(-1, 1)
pp["emp"] = pp.employees.fillna(0)
both_na = pp.fixed_assets.isna() & pp.current_assets.isna()
pp["assets"] = (pp.fixed_assets.fillna(0) + pp.current_assets.fillna(0) + pp.prepaid_exp.fillna(0)).where(~both_na)
pp["caen4"] = pd.to_numeric(pp.caen, errors="coerce")
print("total assets missing (both fixed and current blank), by year:", pp.groupby("year").assets.apply(lambda s: round(100 * s.isna().mean(), 2)).to_dict())

def controls_for(y, q): return [c for c in range(2014, 2026) if c != y and all(abs(n / value_at(c, q) - 1) > 0.25 for n in notches(c))]
lag = pp[["year", "cui", "margin", "emp", "assets"]].rename(columns={"margin": "margin_lag", "emp": "emp_lag", "assets": "assets_lag"}); lag["year"] = lag.year + 1
pl = pp.merge(lag, on=["year", "cui"], how="inner")                             # firm-years with a t-1 statement
pos = pp.set_index(["year", "cui"])[["margin"]]                                  # margin lookup for t+k outcomes

def outcomes(d, t):
    """d: firm-years of year t. Returns dict of shares/medians at t+1, t+2 and the per-firm arrays for the bootstrap."""
    out = {"n": len(d)}; arrs = {}
    for k in (1, 2):
        yk = t + k
        if yk > 2025: out.update({f"filed_{k}": np.nan, f"pos_{k}": np.nan, f"medmargin_{k}": np.nan}); continue
        filed = d.cui.isin(filers[yk]).values.astype(float)
        mk = pos.reindex(pd.MultiIndex.from_arrays([np.full(len(d), yk), d.cui.values])).margin.values   # NaN if no positive-revenue statement
        posk = np.where(np.isnan(mk), np.nan, (mk > 0).astype(float))
        arrs[k] = (filed, posk, mk)
        out[f"filed_{k}"] = filed.mean(); out[f"pos_{k}"] = np.nanmean(posk) if np.isfinite(posk).any() else np.nan
        out[f"medmargin_{k}"] = np.nanmedian(mk) if np.isfinite(mk).any() else np.nan
    return out, arrs

def boot(arrs, reps=500):
    se = {}
    for k, (filed, posk, mk) in arrs.items():
        n = len(filed); idx = rs.integers(0, n, (reps, n))
        se[f"filed_{k}_se"] = np.std(filed[idx].mean(1)); se[f"pos_{k}_se"] = np.std(np.nanmean(posk[idx], 1)); se[f"medmargin_{k}_se"] = np.std(np.nanmedian(mk[idx], 1))
    return se

IN_YEAR = [(l, y, loc) for l, y, loc in TARGETS if "micro" in l and 2016 <= y <= 2023]

def test1_groups(t, loc, extra=None):
    """Return treated, comparison (a) and comparison (b) firm-year frames for notch year t, optionally filtered by `extra`(frame)->mask."""
    q = quantile_of(t, loc); ctr = [c for c in controls_for(t, q) if 2015 <= c <= 2023]
    L = pl[(pl.year == t) & (pl.margin_lag <= 0)]
    if extra is not None: L = L[extra(L)]
    tr = L[(L.revenue >= 0.95 * loc) & (L.revenue < loc)]
    ca = L[(L.revenue >= 0.75 * loc) & (L.revenue < 0.90 * loc)]
    v = np.sort(L.revenue.values); q_lo, q_hi = np.searchsorted(v, 0.95 * loc) / len(v), np.searchsorted(v, loc) / len(v)
    cb = []
    for c in ctr:
        Lc = pl[(pl.year == c) & (pl.margin_lag <= 0)]
        if extra is not None: Lc = Lc[extra(Lc)]
        vc = np.sort(Lc.revenue.values); lo, hi = vc[min(int(q_lo * len(vc)), len(vc) - 1)], vc[min(int(q_hi * len(vc)), len(vc) - 1)]
        cb.append(Lc[(Lc.revenue >= lo) & (Lc.revenue < hi)])
    return tr, ca, pd.concat(cb) if cb else L.iloc[0:0], ctr

# ---------- Test 1 ----------
rows = []; pooled = {"treated": [], "comp_a_10_25_below": [], "comp_b_control_years": []}
for label, t, loc in IN_YEAR:
    tr, ca, cb, ctr = test1_groups(t, loc)
    for g, d in (("treated", tr), ("comp_a_10_25_below", ca), ("comp_b_control_years", cb)):
        if g == "comp_b_control_years":
            # outcomes for control-year firms are measured at c+1, c+2
            parts = [outcomes(d[d.year == c], c) for c in ctr if (d.year == c).any()]
            o = {"n": int(sum(p[0]["n"] for p in parts))}
            for k in (1, 2):
                filed = np.concatenate([p[1][k][0] for p in parts if k in p[1]]); posk = np.concatenate([p[1][k][1] for p in parts if k in p[1]]); mk = np.concatenate([p[1][k][2] for p in parts if k in p[1]])
                o[f"filed_{k}"] = filed.mean(); o[f"pos_{k}"] = np.nanmean(posk); o[f"medmargin_{k}"] = np.nanmedian(mk)
                o.update(boot({k: (filed, posk, mk)}))
            pooled[g].append(pd.DataFrame({"filed_1": np.concatenate([p[1][1][0] for p in parts]), "pos_1": np.concatenate([p[1][1][1] for p in parts]), "m_1": np.concatenate([p[1][1][2] for p in parts]),
                                           "filed_2": np.concatenate([p[1][2][0] for p in parts]), "pos_2": np.concatenate([p[1][2][1] for p in parts]), "m_2": np.concatenate([p[1][2][2] for p in parts])}))
        else:
            o, arrs = outcomes(d, t); o.update(boot(arrs))
            pooled[g].append(pd.DataFrame({"filed_1": arrs[1][0], "pos_1": arrs[1][1], "m_1": arrs[1][2], "filed_2": arrs[2][0], "pos_2": arrs[2][1], "m_2": arrs[2][2]}))
        rows.append(dict(notch=label, year=t, group=g, controls=",".join(map(str, ctr)) if g == "comp_b_control_years" else "", small_cell=o["n"] < MIN_CELL, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()}))
def pooled_row(g, df, extra_label=""):
    o = {"n": len(df)}
    for k in (1, 2):
        f, p_, m = df[f"filed_{k}"].values, df[f"pos_{k}"].values, df[f"m_{k}"].values
        o[f"filed_{k}"] = f.mean(); o[f"pos_{k}"] = np.nanmean(p_); o[f"medmargin_{k}"] = np.nanmedian(m); o.update(boot({k: (f, p_, m)}))
    return dict(notch="pooled 2016-2023" + extra_label, year=0, group=g, controls="", small_cell=o["n"] < MIN_CELL, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()})
P1 = {g: pd.concat(v, ignore_index=True) for g, v in pooled.items()}
for g in pooled: rows.append(pooled_row(g, P1[g]))
T1 = pd.DataFrame(rows)
# differences treated minus each comparison, pooled, with SEs from independent bootstraps
diff = []
for g in ("comp_a_10_25_below", "comp_b_control_years"):
    a = T1[(T1.notch == "pooled 2016-2023") & (T1.group == "treated")].iloc[0]; b = T1[(T1.notch == "pooled 2016-2023") & (T1.group == g)].iloc[0]
    for k in (1, 2):
        for stat in ("filed", "pos", "medmargin"):
            d = a[f"{stat}_{k}"] - b[f"{stat}_{k}"]; se = np.sqrt(a[f"{stat}_{k}_se"] ** 2 + b[f"{stat}_{k}_se"] ** 2)
            diff.append(dict(comparison=g, horizon=k, stat=stat, treated=round(a[f"{stat}_{k}"], 4), comparison_value=round(b[f"{stat}_{k}"], 4), diff=round(d, 4), se=round(se, 4), t=round(d / se, 2) if se > 0 else np.nan))
T1d = pd.DataFrame(diff)
print("\nTest 1. Loss-making bunchers' outcomes at t+1, t+2:\n" + T1.drop(columns=["controls"]).to_string(index=False)); print("\nTest 1 pooled differences:\n" + T1d.to_string(index=False))
T1.to_csv(f"{OUT}/rev12_test1_transitions.csv", index=False); T1d.to_csv(f"{OUT}/rev12_test1_pooled_diff.csv", index=False)

# ---------- Test 2 ----------
def anaf_flags(path):
    a = pd.read_csv(path, sep="|", encoding="utf-8-sig", usecols=["COD_FISCAL", "IMP100", "IMP120"], dtype=str, on_bad_lines="skip", engine="c", quoting=3, index_col=False)
    a["cui"] = pd.to_numeric(a.COD_FISCAL, errors="coerce"); a = a.dropna(subset=["cui"]).drop_duplicates("cui"); a["cui"] = a.cui.astype("int64")
    a["micro"] = a.IMP120.str.strip() == "DA"; a["profit"] = a.IMP100.str.strip() == "DA"; return a.set_index("cui")[["micro", "profit"]]
F23 = anaf_flags(f"{ROOT}/data/raw/anaf/date_identificare_platitori_2023.csv"); F24 = anaf_flags(f"{ROOT}/data/raw/anaf/anaf2024/date_identificare_platitori_2024.csv")
s = {y: pp[pp.year == y].set_index("cui") for y in (2022, 2023, 2024)}
base = s[2022][s[2022].micro & (s[2022].revenue / fx[2022] < 500e3) & (s[2022].emp >= 1) & ~s[2022].caen4.between(5500, 5699)]
base = base.join(s[2023][["revenue", "margin", "tax", "caen4"]].rename(columns=lambda c: c + "_23"), how="inner")
base = base[base.revenue_23 / fx[2022] < 500e3]                                   # in-year 2023 test at the end-2022 rate
base = base.join(s[2024][["margin"]].rename(columns={"margin": "margin_24"}), how="left")
m22, m23, m24 = base.margin, base.margin_23, base.margin_24
base["group"] = np.select([(m22 <= 0) & (m23 <= 0) & (m24 <= 0), (m23 <= 0) & (m22 > 0) & (m24 > 0), (m23 > 0) & (m23 <= 0.0625), m23 > 0.0625, (m23 <= 0) & m24.isna(), m23 <= 0],
                          ["persistent loss (2022-2024)", "one-year loss (2023 only)", "low positive (0-6.25%)", "high (>6.25%)", "loss in 2023, no 2024 statement", "other loss pattern"], default="unclassified")
for snap, F in (("Aug 2023", F23), ("Jun 2024", F24)):
    base[f"in_reg_{snap}"] = base.index.isin(F.index); base[f"micro_{snap}"] = F.micro.reindex(base.index).fillna(False).astype(bool).values; base[f"profit_{snap}"] = F.profit.reindex(base.index).fillna(False).astype(bool).values
firms = pd.read_parquet(f"{ROOT}/data/onrc_firms.parquet", columns=["cui", "reg_date"]).drop_duplicates("cui").set_index("cui").reg_date
base["age_2023"] = 2023 - firms.reindex(base.index).dt.year.values
nadm = pd.read_parquet(f"{ROOT}/data/onrc_person_firm.parquet", columns=["cui", "person_id"]).dropna().groupby("cui").person_id.nunique()
base["n_persons"] = nadm.reindex(base.index).values
CONSULT = {7022, 7021, 7010, 6202, 7490, 7111, 7112}        # consulting-type CAEN codes (management, PR, head offices, IT consultancy, other professional, architecture and engineering consultancy)
base["consult"] = base.caen4_23.isin(CONSULT) | base.caen4.isin(CONSULT)
print(f"\nTest 2 sample: {len(base):,} firms; consulting-type CAEN {base.consult.mean()*100:.1f}%; single linked person {(base.n_persons == 1).mean()*100:.1f}%; in registry Aug 2023 {base['in_reg_Aug 2023'].mean()*100:.1f}%")

def t2_rows(d, sample):
    out = []
    for g, dg in list(d.groupby("group")) + [("all", d)]:
        r = dict(sample=sample, group=g, n=len(dg), small_cell=len(dg) < MIN_CELL)
        for snap in ("Aug 2023", "Jun 2024"):
            m = dg[f"micro_{snap}"].values.astype(float); idx = rs.integers(0, len(dg), (500, len(dg))) if len(dg) else None
            r[f"in_registry_{snap}_pct"] = round(100 * dg[f"in_reg_{snap}"].mean(), 1); r[f"micro_{snap}_pct"] = round(100 * m.mean(), 1); r[f"micro_{snap}_se"] = round(100 * np.std(m[idx].mean(1)), 2) if len(dg) else np.nan
            r[f"profit_{snap}_pct"] = round(100 * dg[f"profit_{snap}"].mean(), 1)
            r[f"micro_{snap}_among_registered_pct"] = round(100 * dg.loc[dg[f"in_reg_{snap}"], f"micro_{snap}"].mean(), 1) if dg[f"in_reg_{snap}"].any() else np.nan
        out.append(r)
    return out
T2 = pd.DataFrame(t2_rows(base, "baseline") + t2_rows(base[~base.consult], "drop consulting-type CAEN") + t2_rows(base[base.n_persons == 1], "single administrator/representative"))
print("\nTest 2. Share registered for the micro tax after the 2023 opt-out, by margin pattern:\n" + T2.to_string(index=False)); T2.to_csv(f"{OUT}/rev12_test2_optout.csv", index=False)

# groups that do not condition on the 2024 margin, since a firm that left for profit tax has a reason to report a loss in 2024
base["group_2yr"] = np.select([(m22 <= 0) & (m23 <= 0), (m22 > 0) & (m23 <= 0), (m22 <= 0) & (m23 > 0), (m22 > 0.0625) & (m23 > 0.0625)],
                              ["loss in 2022 and 2023", "profit 2022, loss 2023", "loss 2022, profit 2023", "margin above 6.25% in 2022 and 2023"], default="other")
b2 = base.rename(columns={"group": "group_3yr", "group_2yr": "group"})
T2b = pd.DataFrame(t2_rows(b2, "baseline, groups on 2022-2023 only")); print("\nTest 2, groups defined on 2022-2023 only:\n" + T2b.to_string(index=False)); T2b.to_csv(f"{OUT}/rev12_test2_optout_2yr.csv", index=False)
PL = base[base.group == "persistent loss (2022-2024)"]
rows = []
for snap in ("Aug 2023", "Jun 2024"):
    st = PL[PL[f"micro_{snap}"]]; tax = st.tax_23.fillna(0); rate = 100 * tax / st.revenue_23
    rows.append(dict(stayers_defined_by=snap, n=len(st), small_cell=len(st) < MIN_CELL, tax_2023_median_lei=round(tax.median()), tax_2023_mean_lei=round(tax.mean()), tax_2023_p25_lei=round(tax.quantile(.25)), tax_2023_p75_lei=round(tax.quantile(.75)),
                     tax_2023_total_mlei=round(tax.sum() / 1e6, 2), rate_median_pct=round(rate.median(), 2), rate_mean_pct=round(rate.mean(), 2), rate_p25_pct=round(rate.quantile(.25), 2), rate_p75_pct=round(rate.quantile(.75), 2),
                     share_tax_zero_pct=round(100 * (tax <= 0).mean(), 1), median_revenue_2023_lei=round(st.revenue_23.median()), median_loss_2023_pct_of_revenue=round(-100 * st.margin_23.median(), 2)))
T2t = pd.DataFrame(rows); print("\nTest 2. Micro tax accrued in 2023 by persistent-loss stayers:\n" + T2t.to_string(index=False)); T2t.to_csv(f"{OUT}/rev12_test2_tax_paid.csv", index=False)

rows = []
for snap in ("Aug 2023", "Jun 2024"):
    for status, d in (("stayed (micro flag)", PL[PL[f"micro_{snap}"]]), ("left (registered, no micro flag)", PL[PL[f"in_reg_{snap}"] & ~PL[f"micro_{snap}"]]), ("not in registry", PL[~PL[f"in_reg_{snap}"]])):
        rows.append(dict(snapshot=snap, status=status, n=len(d), small_cell=len(d) < MIN_CELL, median_employees_2022=rnd(d.emp.median()), share_employees_ge2_pct=rnd(100 * (d.emp >= 2).mean(), 1),
                         median_assets_2022_klei=rnd(d.assets.median() / 1e3, 1), median_revenue_2022_klei=rnd(d.revenue.median() / 1e3, 1), median_age_2023=rnd(d.age_2023.median()), share_age_le3_pct=rnd(100 * (d.age_2023 <= 3).mean(), 1),
                         median_margin_2022_pct=rnd(100 * d.margin.median(), 1), median_margin_2023_pct=rnd(100 * d.margin_23.median(), 1), consulting_caen_pct=rnd(100 * d.consult.mean(), 1), single_person_pct=rnd(100 * (d.n_persons == 1).mean(), 1)))
T2s = pd.DataFrame(rows); print("\nTest 2. Persistent-loss firms: stayers vs leavers:\n" + T2s.to_string(index=False)); T2s.to_csv(f"{OUT}/rev12_test2_stayers_leavers.csv", index=False)
# cross-check inference vs registry for the whole base sample (2022 inference says micro; where is it in Aug 2023?)
print("\nTest 2 check: 2022 inferred micro firms in the sample, Aug 2023 registry status:", base.groupby(np.select([base["micro_Aug 2023"], base["profit_Aug 2023"], base["in_reg_Aug 2023"]], ["micro", "profit", "registered, neither"], default="not in registry")).size().to_dict())

# ---------- Test 3 ----------
def hist_arr(v, loc, bw=0.01, half=0.20):
    edges = loc * (1 + np.arange(-half, half + bw / 2, bw)); c, _ = np.histogram(v, bins=edges); return c.astype(float)
def dib_group(t, loc, ctr, sel):
    """Loss-group estimator for firm-years selected by sel(frame)->mask, matched at the group's own quantile, 2,000 draws."""
    arr = {}
    for c in [t] + ctr:
        d = pl[(pl.year == c) & (pl.margin_lag <= 0)]; d = d[sel(d, c)]; arr[c] = np.sort(d.revenue.values)
    if len(arr[t]) == 0: return None
    qg = np.searchsorted(arr[t], loc) / len(arr[t]); ct = hist_arr(arr[t], loc); st = ct / ct.sum()
    ccs = [hist_arr(arr[c], arr[c][min(int(qg * len(arr[c])), len(arr[c]) - 1)]) for c in ctr]; sc = np.mean([cc / cc.sum() for cc in ccs], axis=0)
    b = (st[15:20] - sc[15:20]).sum() / sc[15:20].mean(); exc = (st[15:20] - sc[15:20]).sum() * ct.sum(); se = bootstrap(ct, ccs, 0.01, 0.05, 0.20, reps=2000)
    return dict(firms_in_window=int(ct.sum()), b=round(b, 3), se=round(se, 3), excess_firms=int(round(exc)), excess_pct_of_window=round(100 * exc / ct.sum(), 2), bunchers_0_5=int(ct[15:20].sum()))
# window-median total assets of loss firms in each year's window (own window), for the assets split
def window_median_assets(c, loc_c):
    d = pl[(pl.year == c) & (pl.margin_lag <= 0) & (pl.revenue >= 0.8 * loc_c) & (pl.revenue < 1.2 * loc_c)]; return d.assets_lag.median()
rows = []
for label, t, loc in IN_YEAR:
    q = quantile_of(t, loc); ctr = [c for c in controls_for(t, q) if c >= 2015]
    # loss-group location in each control year (own quantile, as in Table 3)
    Lt = np.sort(pl[(pl.year == t) & (pl.margin_lag <= 0)].revenue.values); qg = np.searchsorted(Lt, loc) / len(Lt)
    locs = {t: loc}
    for c in ctr:
        Lc = np.sort(pl[(pl.year == c) & (pl.margin_lag <= 0)].revenue.values); locs[c] = Lc[min(int(qg * len(Lc)), len(Lc) - 1)]
    med = {c: window_median_assets(c, locs[c]) for c in locs}
    splits = {"all loss firms": lambda d, c: np.ones(len(d), bool),
              "headcount t-1: 0-1": lambda d, c: d.emp_lag <= 1, "headcount t-1: 2+": lambda d, c: d.emp_lag >= 2,
              "assets t-1: below window median": lambda d, c: d.assets_lag.notna() & (d.assets_lag < med[c]), "assets t-1: above window median": lambda d, c: d.assets_lag.notna() & (d.assets_lag >= med[c])}
    for name, sel in splits.items():
        r = dib_group(t, loc, ctr, sel)
        if r is None: continue
        rows.append(dict(notch=label, year=t, subgroup=name, controls=",".join(map(str, ctr)), window_median_assets_t_klei=round(med[t] / 1e3, 1) if "assets" in name else np.nan, small_cell=r["firms_in_window"] < MIN_CELL, **r))
T3 = pd.DataFrame(rows); print("\nTest 3. Loss-group difference-in-bunching within subgroups:\n" + T3.drop(columns=["controls"]).to_string(index=False)); T3.to_csv(f"{OUT}/rev12_test3_subgroups.csv", index=False)

# Test 1 transitions within the Test 3 subgroups (pooled over notches)
rows = []
for name, extra in (("headcount t-1: 0-1", lambda d: d.emp_lag <= 1), ("headcount t-1: 2+", lambda d: d.emp_lag >= 2),
                    ("assets t-1: below window median", "assets_lo"), ("assets t-1: above window median", "assets_hi")):
    acc = {"treated": [], "comp_a_10_25_below": [], "comp_b_control_years": []}
    for label, t, loc in IN_YEAR:
        if isinstance(extra, str):
            # assets split relative to the window median of the loss group in each year's own window (same rule as Test 3)
            q = quantile_of(t, loc); ctr0 = [c for c in controls_for(t, q) if 2015 <= c <= 2023]
            Lt = np.sort(pl[(pl.year == t) & (pl.margin_lag <= 0)].revenue.values); qg = np.searchsorted(Lt, loc) / len(Lt); locs = {t: loc}
            for c in ctr0:
                Lc = np.sort(pl[(pl.year == c) & (pl.margin_lag <= 0)].revenue.values); locs[c] = Lc[min(int(qg * len(Lc)), len(Lc) - 1)]
            med = {c: window_median_assets(c, locs[c]) for c in locs}
            f = (lambda d: d.assets_lag.notna() & (d.assets_lag < d.year.map(med))) if extra == "assets_lo" else (lambda d: d.assets_lag.notna() & (d.assets_lag >= d.year.map(med)))
        else: f = extra
        tr, ca, cb, ctr = test1_groups(t, loc, extra=f)
        for g, d in (("treated", tr), ("comp_a_10_25_below", ca), ("comp_b_control_years", cb)):
            if g == "comp_b_control_years":
                parts = [outcomes(d[d.year == c], c) for c in ctr if (d.year == c).any()]
                if not parts: continue
                acc[g].append(pd.DataFrame({f"{s_}_{k}": np.concatenate([p[1][k][i] for p in parts]) for k in (1, 2) for i, s_ in enumerate(("filed", "pos", "m"))}))
            else:
                if len(d) == 0: continue
                o, arrs = outcomes(d, t); acc[g].append(pd.DataFrame({f"{s_}_{k}": arrs[k][i] for k in (1, 2) for i, s_ in enumerate(("filed", "pos", "m"))}))
    for g in acc:
        if acc[g]: rows.append(dict(subgroup=name, **pooled_row(g, pd.concat(acc[g], ignore_index=True))))
T13 = pd.DataFrame(rows).drop(columns=["notch", "year", "controls"]); print("\nTest 1 within Test 3 subgroups (pooled 2016-2023):\n" + T13.to_string(index=False)); T13.to_csv(f"{OUT}/rev12_test1_by_subgroup.csv", index=False)
print("\ndone")

# ---------- Test 3 pooled over notches: excess firms over counterfactual firms, weights = firms in window ----------
T3 = pd.read_csv(f"{OUT}/rev12_test3_subgroups.csv"); rows = []
for name, g in T3.groupby("subgroup", sort=False):
    w = g.firms_in_window / g.firms_in_window.sum()
    rows.append(dict(subgroup=name, notches=len(g), firms_in_window=int(g.firms_in_window.sum()), excess_firms=int(g.excess_firms.sum()), excess_pct_of_window=round(100 * g.excess_firms.sum() / g.firms_in_window.sum(), 2),
                     b_weighted=round((w * g.b).sum(), 3), b_weighted_se=round(np.sqrt(((w * g.se) ** 2).sum()), 3), notches_b_larger_than_complement=np.nan))
T3p = pd.DataFrame(rows)
for a, b_ in (("headcount t-1: 0-1", "headcount t-1: 2+"), ("assets t-1: below window median", "assets t-1: above window median")):
    ga, gb = T3[T3.subgroup == a].set_index("year").b, T3[T3.subgroup == b_].set_index("year").b
    T3p.loc[T3p.subgroup == a, "notches_b_larger_than_complement"] = int((ga > gb.reindex(ga.index)).sum()); T3p.loc[T3p.subgroup == b_, "notches_b_larger_than_complement"] = int((gb > ga.reindex(gb.index)).sum())
print("\nTest 3 pooled:\n" + T3p.to_string(index=False)); T3p.to_csv(f"{OUT}/rev12_test3_pooled.csv", index=False)

# ---------- Check 4: are the persistent-loss leavers dying firms? Survival to 2025 and trade-register status (snapshot 2 Sep 2026) ----------
st_ = pd.read_parquet(f"{ROOT}/data/onrc_firms.parquet", columns=["cui", "stare"]).drop_duplicates("cui").set_index("cui").stare
st_ = pd.to_numeric(st_, errors="coerce")
DEAD = {1084, 1049, 1052, 1070, 1139}; SUSP = {1074, 2120}      # radiată, dizolvare, lichidare, faliment, Law 85/2014 / întrerupere temporară, suspendare expirată
rev24 = s[2024].revenue; rev25 = pp[pp.year == 2025].set_index("cui").revenue
def surv(d):
    stt = st_.reindex(d.index)
    return dict(n=len(d), small_cell=len(d) < MIN_CELL, filed_2024_pct=rnd(100 * d.index.isin(filers[2024]).mean()), filed_2025_pct=rnd(100 * d.index.isin(filers[2025]).mean()),
                posrev_2024_pct=rnd(100 * rev24.reindex(d.index).gt(0).mean()), posrev_2025_pct=rnd(100 * rev25.reindex(d.index).gt(0).mean()),
                dead_by_sep2026_pct=rnd(100 * stt.isin(DEAD).mean()), suspended_pct=rnd(100 * stt.isin(SUSP).mean()), active_status_pct=rnd(100 * (stt == 1048).mean()),
                median_rev2024_over_rev2022=rnd((rev24.reindex(d.index) / d.revenue).median(), 2))
rows = []
for gname, G in (("persistent loss (2022-2024)", base[base.group == "persistent loss (2022-2024)"]), ("loss in 2022 and 2023", base[base.group_2yr == "loss in 2022 and 2023"]), ("high (>6.25%)", base[base.group == "high (>6.25%)"]), ("margin above 6.25% in 2022 and 2023", base[base.group_2yr == "margin above 6.25% in 2022 and 2023"])):
    for snap in ("Aug 2023", "Jun 2024"):
        for status, d in (("stayed (micro flag)", G[G[f"micro_{snap}"]], ), ("left (registered, no micro flag)", G[G[f"in_reg_{snap}"] & ~G[f"micro_{snap}"]])):
            rows.append(dict(group=gname, snapshot=snap, status=status, **surv(d)))
T4 = pd.DataFrame(rows); print("\nCheck 4. Survival of stayers and leavers:\n" + T4.to_string(index=False)); T4.to_csv(f"{OUT}/rev12_test2_survival.csv", index=False)
# the opt-out shares recomputed among firms still active: positive-revenue statements in 2024 and 2025
act = base[base.index.isin(rev25[rev25 > 0].index) & base.index.isin(rev24[rev24 > 0].index)]
T2a = pd.DataFrame(t2_rows(act, "active in 2024 and 2025, groups 2022-2024") + t2_rows(act.rename(columns={"group": "group_3yr", "group_2yr": "group"}), "active in 2024 and 2025, groups 2022-2023 only"))
print("\nCheck 4. Opt-out shares among firms with positive revenue in 2024 and 2025:\n" + T2a[["sample", "group", "n", "micro_Aug 2023_pct", "micro_Aug 2023_se", "micro_Jun 2024_pct", "micro_Jun 2024_se"]].to_string(index=False)); T2a.to_csv(f"{OUT}/rev12_test2_optout_active.csv", index=False)
# differentials (loss group minus the profitable group), full sample and active sample
rows = []
for samp, T in (("all firms", T2), ("all firms, groups 2022-2023 only", T2b), ("active 2024-2025", T2a[T2a["sample"].str.contains("2022-2024")]), ("active 2024-2025, groups 2022-2023 only", T2a[T2a["sample"].str.contains("2022-2023")])):
    T = T[T["sample"] == T["sample"].iloc[0]].set_index("group")
    lg, hg = ("loss in 2022 and 2023", "margin above 6.25% in 2022 and 2023") if "2022-2023" in samp else ("persistent loss (2022-2024)", "high (>6.25%)")
    for snap in ("Aug 2023", "Jun 2024"):
        d_ = T.loc[hg, f"micro_{snap}_pct"] - T.loc[lg, f"micro_{snap}_pct"]; se = np.sqrt(T.loc[hg, f"micro_{snap}_se"] ** 2 + T.loc[lg, f"micro_{snap}_se"] ** 2)
        rows.append(dict(sample=samp, snapshot=snap, loss_group=lg, n_loss=int(T.loc[lg, "n"]), micro_loss_pct=T.loc[lg, f"micro_{snap}_pct"], profitable_group=hg, n_profitable=int(T.loc[hg, "n"]), micro_profitable_pct=T.loc[hg, f"micro_{snap}_pct"], differential_exit_pp=round(d_, 1), se=round(se, 2)))
T2d = pd.DataFrame(rows); print("\nCheck 4. Differential exit, profitable minus loss group (points):\n" + T2d.to_string(index=False)); T2d.to_csv(f"{OUT}/rev12_test2_differential.csv", index=False)

# ---------- Check 5: zero vs one employee in t-1, 2018-2022, when the no-employee rate was 3 percent ----------
rows = []
for label, t, loc in [(l, y, loc) for l, y, loc in IN_YEAR if 2018 <= y <= 2022]:
    q = quantile_of(t, loc); ctr = [c for c in controls_for(t, q) if c >= 2015]
    for name, sel in (("headcount t-1: 0", lambda d, c: d.emp_lag == 0), ("headcount t-1: 1", lambda d, c: d.emp_lag == 1), ("headcount t-1: 2+", lambda d, c: d.emp_lag >= 2)):
        r = dib_group(t, loc, ctr, sel)
        if r is None: continue
        rows.append(dict(notch=label, year=t, subgroup=name, controls=",".join(map(str, ctr)), small_cell=r["firms_in_window"] < MIN_CELL, **r))
T5 = pd.DataFrame(rows)
for name, g in T5.groupby("subgroup", sort=False):
    w_ = g.firms_in_window / g.firms_in_window.sum()
    T5 = pd.concat([T5, pd.DataFrame([dict(notch="pooled 2018-2022", year=0, subgroup=name, controls="", small_cell=False, firms_in_window=int(g.firms_in_window.sum()), b=round((w_ * g.b).sum(), 3), se=round(np.sqrt(((w_ * g.se) ** 2).sum()), 3),
                                            excess_firms=int(g.excess_firms.sum()), excess_pct_of_window=round(100 * g.excess_firms.sum() / g.firms_in_window.sum(), 2), bunchers_0_5=int(g.bunchers_0_5.sum()))])], ignore_index=True)
print("\nCheck 5. Loss-group bunching by exact headcount in t-1, 2018-2022 (no-employee rate 3%):\n" + T5.drop(columns=["controls"]).to_string(index=False)); T5.to_csv(f"{OUT}/rev12_test3_zero_vs_one.csv", index=False)
print("\ndone (checks 4-5)")

# ---------- Check 6: was the exit voluntary? Employees in 2023 and 2024 for stayers and leavers; differential among firms that kept an employee ----------
base["emp_23"] = s[2023].emp.reindex(base.index).values; base["emp_24"] = s[2024].emp.reindex(base.index).values
rows = []
for gname, G in (("persistent loss (2022-2024)", base[base.group == "persistent loss (2022-2024)"]), ("loss in 2022 and 2023", base[base.group_2yr == "loss in 2022 and 2023"]), ("high (>6.25%)", base[base.group == "high (>6.25%)"])):
    for snap in ("Aug 2023", "Jun 2024"):
        for status, d in (("stayed (micro flag)", G[G[f"micro_{snap}"]]), ("left (registered, no micro flag)", G[G[f"in_reg_{snap}"] & ~G[f"micro_{snap}"]])):
            rows.append(dict(group=gname, snapshot=snap, status=status, n=len(d), small_cell=len(d) < MIN_CELL, zero_employees_2023_pct=rnd(100 * (d.emp_23 == 0).mean()), zero_employees_2024_pct=rnd(100 * (d.emp_24.fillna(-1) == 0).mean()),
                             no_2024_statement_pct=rnd(100 * d.emp_24.isna().mean()), median_employees_2023=rnd(d.emp_23.median()), consulting_caen_pct=rnd(100 * d.consult.mean())))
T6 = pd.DataFrame(rows); print("\nCheck 6. Employee status after 2022, stayers vs leavers:\n" + T6.to_string(index=False)); T6.to_csv(f"{OUT}/rev12_test2_employee_status.csv", index=False)
kept = base[(base.emp_23 >= 1) & (base.emp_24 >= 1) & ~base.consult]       # kept an employee through 2024 and outside consulting codes: exit could not have been forced by the employee rule or the consulting cap
T2k = pd.DataFrame(t2_rows(kept, "kept >=1 employee 2023-2024, no consulting CAEN, groups 2022-2024") + t2_rows(kept.rename(columns={"group": "group_3yr", "group_2yr": "group"}), "kept >=1 employee 2023-2024, no consulting CAEN, groups 2022-2023 only"))
print("\nCheck 6. Opt-out shares among firms that kept an employee through 2024:\n" + T2k[["sample", "group", "n", "micro_Aug 2023_pct", "micro_Aug 2023_se", "micro_Jun 2024_pct", "micro_Jun 2024_se"]].to_string(index=False)); T2k.to_csv(f"{OUT}/rev12_test2_optout_kept_employee.csv", index=False)
rows = []
for samp, T in (("kept employee, no consulting", T2k[T2k["sample"].str.contains("2022-2024")]), ("kept employee, no consulting, groups 2022-2023 only", T2k[T2k["sample"].str.contains("2022-2023")])):
    T = T.set_index("group"); lg, hg = ("loss in 2022 and 2023", "margin above 6.25% in 2022 and 2023") if "2022-2023" in samp else ("persistent loss (2022-2024)", "high (>6.25%)")
    for snap in ("Aug 2023", "Jun 2024"):
        d_ = T.loc[hg, f"micro_{snap}_pct"] - T.loc[lg, f"micro_{snap}_pct"]; se = np.sqrt(T.loc[hg, f"micro_{snap}_se"] ** 2 + T.loc[lg, f"micro_{snap}_se"] ** 2)
        rows.append(dict(sample=samp, snapshot=snap, loss_group=lg, n_loss=int(T.loc[lg, "n"]), micro_loss_pct=T.loc[lg, f"micro_{snap}_pct"], profitable_group=hg, n_profitable=int(T.loc[hg, "n"]), micro_profitable_pct=T.loc[hg, f"micro_{snap}_pct"], differential_exit_pp=round(d_, 1), se=round(se, 2)))
T2d = pd.concat([T2d, pd.DataFrame(rows)], ignore_index=True); print("\nDifferential exit, all samples:\n" + T2d.to_string(index=False)); T2d.to_csv(f"{OUT}/rev12_test2_differential.csv", index=False)
print("\ndone (check 6)")
