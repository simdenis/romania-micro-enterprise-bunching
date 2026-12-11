"""Generate LaTeX tables for the paper from outputs/*.csv and the panel. Run from the project root with .venv."""
import os, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f"{ROOT}/outputs"; T = f"{ROOT}/paper/tables"
os.makedirs(T, exist_ok=True)
def w(name, s): open(f"{T}/{name}.tex", "w").write(s)
import re as _re
def nz(c):
    """Print signed zero as zero: a rounded value of -0, +0, -0.0, +0.00 etc. (bare or in parentheses) loses its sign. Applied to every cell of every table."""
    return _re.sub(r"(?<![\d.\-+])[-+](0(?:\.0+)?)(?![\d.])", r"\1", c)
def tab(cols, rows, align, caption, label, note=None, size=r"\small", landscape=False, resize=True, placement="!tbp"):
    s = ([r"\begin{landscape}"] if landscape else []) + [rf"\begin{{table}}[{placement}]\centering", size, rf"\caption{{{caption}}}\label{{{label}}}", ((r"\resizebox{\linewidth}{!}{%" + "\n") if resize else r"\setlength{\tabcolsep}{3.5pt}" + "\n") + rf"\begin{{tabular}}{{{align}}}\toprule", " & ".join(cols) + r" \\ \midrule"]
    s += [" & ".join(nz(str(x)) for x in r) + r" \\" for r in rows]
    s += [r"\bottomrule\end{tabular}" + ("}" if resize else "")]
    if note: s += [rf"\begin{{minipage}}{{0.95\linewidth}}\vspace{{2pt}}\footnotesize {note}\end{{minipage}}"]
    s += [r"\end{table}"] + ([r"\end{landscape}"] if landscape else []); return "\n".join(s)
fx = pd.read_csv(f"{ROOT}/data/bnr_eur_yearend.csv").set_index("year")["eur_ron"]

# panel summary
p = pd.read_parquet(f"{ROOT}/data/statements_2014_2025.parquet", columns=["year", "cui", "revenue", "turnover", "employees"]).drop_duplicates(["year", "cui"])
neg = p[p.revenue < 0].groupby("year").size()
g = p.groupby("year").agg(firms=("cui", "size"), pos=("revenue", lambda s: (s > 0).sum()), med=("revenue", lambda s: s[s > 0].median()), emp=("employees", lambda s: s.fillna(0).median()))
rows = [(int(y), f"{int(r.firms):,}", f"{int(r.pos):,}", f"{r.med/1e3:,.0f}", f"{fx[y]:.4f}") for y, r in g.iterrows()]
w("panel", tab(["Year", "Firm-years", "Revenue $>0$", "Median revenue (k lei)", "EUR/RON, 31 Dec"], rows, "lrrrr",
    "Statement panel, 2014--2025", "tab:panel", f"Source: Ministry of Finance annual financial statements (micro-entity and full forms) via data.gov.ro; BNR year-end reference rate. Median revenue is over firms with positive revenue. 32 duplicated firm-years (30 in 2016) removed; firm-years with negative revenue, {int(neg.loc[:2023].min()):,} to {int(neg.loc[:2023].max()):,} a year in 2014--2023 and about {int(round(neg.loc[2024:].mean(), -1)):,} in 2024 and 2025, are excluded from all windows."))

# regime cross-check 2023
ct = pd.read_csv(f"{OUT}/regime_crosscheck_2023.csv", index_col=0)
order = ["micro", "micro_loss", "profit", "no_tax", "ambiguous", "other"]; reglab = {"micro": "Micro (tax $\\approx$ 1--3\\% of revenue)", "micro_loss": "Micro (tax $>0$, pre-tax loss)", "profit": "Profit tax ($\\approx$ 16\\% of profit)", "no_tax": "No tax paid", "ambiguous": "Ambiguous", "other": "Other"}
rows = [(reglab[r], f"{ct.loc[r,'flag_micro']:,}", f"{ct.loc[r,'flag_profit']:,}", f"{ct.loc[r,'flag_none']+ct.loc[r,'flag_both']:,}", f"{ct.loc[r,'not_in_anaf']:,}") for r in order if r in ct.index]
core = ct.loc[["micro", "micro_loss", "profit"], ["flag_micro", "flag_profit"]]
agree = (core.loc["micro", "flag_micro"] + core.loc["micro_loss", "flag_micro"] + core.loc["profit", "flag_profit"]) / core.values.sum()
w("crosscheck", tab(["Regime inferred from statements", "ANAF: micro", "ANAF: profit", "ANAF: other/none", "Not in ANAF"], rows, "lrrrr",
    "Tax regime inferred from the 2023 statements versus the ANAF tax-vector flag (snapshot of 31 August 2023)", "tab:crosscheck",
    f"ANAF flags: IMP120 = registered for micro-enterprise income tax, IMP100 = registered for profit tax. Where both measures are decisive, they agree for {agree*100:.1f}\\% of firms."))



# VAT
v = pd.read_csv(f"{OUT}/vat_bunching_stats.csv")
v = pd.concat([v, pd.read_csv(f"{OUT}/rev2_vat_395k.csv").query("year == 2025")], ignore_index=True)
rows = [(int(r.year), f"{int(r.vat_threshold_lei):,}", f"{int(r.firms_in_window):,}", f"{r.excess_mass_b:.2f}") for _, r in v.iterrows()]
w("vat", tab(["Year", "VAT threshold (lei)", "Firms in window", "$b$ (polynomial)"], rows, "lrrr",
    "Bunching of net turnover at the VAT registration threshold", "tab:vat", "Polynomial counterfactual (degree 5, three bins excluded on each side), 2,000-lei bins, window $\\pm$40\\%. The threshold rose to 395,000 lei on 1 September 2025; the two 2025 rows test the old and the new location (at 395,000 lei the 2024 placebo gives 0.62)."))

# employees
e = pd.read_csv(f"{OUT}/employee_margin.csv", index_col=0); et = pd.read_csv(f"{OUT}/employee_transitions_all.csv")
rows = [(int(y), f"{r['0']:.1f}", f"{r['1']:.1f}", f"{r['2']:.1f}", f"{r['5+']:.1f}", f"{int(r.firms):,}") for y, r in e.iterrows()]
w("emp", tab(["Year", "0 employees", "1", "2", "5+", "Firms"], rows, "lrrrrr", "Employee counts among firms with revenue below \\euro{}500,000 (\\% of firms)", "tab:emp", "Average annual headcount as reported in the statements."))
et = pd.read_csv(f"{OUT}/employee_transitions_conditional.csv")
rows = [(int(r.base_year), f"{int(r.firms_0emp_filing_next):,}", f"{r.to_1emp:.1f}", f"{r.to_2plus:.1f}", f"{r.stay_0emp:.1f}") for _, r in et.iterrows()]
w("emptrans", tab(["Year $t$", "Firms with 0 employees in $t$ filing in $t+1$", "1 employee in $t+1$", "2+ in $t+1$", "Still 0 in $t+1$"], rows, "lrrrr",
    "Transitions of zero-employee firms (revenue below \\euro{}500,000) into the next year, conditional on filing in both years (\\%)", "tab:emptrans", "The one-employee condition was enacted in July 2022 and tested at 31 December 2022. Filing coverage differs across years because some annual files are early uploads, so shares are conditional on a statement being present in $t+1$."))

# splitting pooled
A = pd.read_csv(f"{OUT}/splitting_by_position.csv"); CZ = pd.read_csv(f"{OUT}/splitting_clustered_z.csv")
def pooled(y0, y1, col, g):
    dd = A[(A.year >= y0) & (A.year <= y1) & (A.group == g)]; n = dd.firms.sum(); return (dd[col] / 100 * dd.firms).sum() / n, n
rows = []
for col, key, name in [("pct_sib_new", "sib_new", "Administrator registered another firm, prior 18 months"), ("pct_addr_new", "addr_new", "New firm at the same address, prior 18 months"), ("pct_any_sib", "any_sib", "Administrator runs another firm, any date")]:
    vals = [pooled(2018, 2023, col, g) for g in ["bunchers (0-5% below)", "just above (0-10%)", "control (10-25% below)", "well above (25-100%)"]]
    z = CZ[(CZ.years == "2018--2023") & (CZ.measure == key)].z_clustered.item()
    rows.append((name, *[f"{v[0]*100:.2f}" for v in vals], f"{z:.1f}"))
early = {r.measure: r for _, r in CZ[CZ.years == "2015--2017"].iterrows()}
w("split", tab(["Measure", "Bunchers", "Just above", "10--25\\% below", "25--100\\% above", "$z$"], rows, "p{5.4cm}rrrrr",
    "Sibling-firm indicators by position relative to the threshold, SRLs, pooled 2018--2023", "tab:split",
    f"Pooled shares, \\%. $z$ tests bunchers against firms just above the threshold with standard errors clustered by firm. At the small ceilings of 2015--2017 the corresponding shares for bunchers and firms just above are {early['sib_new'].bunchers:.2f} versus {early['sib_new'].just_above:.2f} ($z = {early['sib_new'].z_clustered:.1f}$) on the administrator measure, {early['addr_new'].bunchers:.2f} versus {early['addr_new'].just_above:.2f} ($z = {early['addr_new'].z_clustered:.1f}$) on the address measure and {early['any_sib'].bunchers:.2f} versus {early['any_sib'].just_above:.2f} ($z = {early['any_sib'].z_clustered:.1f}$) on the any-date measure. Standardising the just-above group to the bunchers' age distribution gives 2.70 versus 2.20 on the administrator measure and 12.26 versus 10.23 on the address measure (Appendix Table~\\ref{{tab:splitage}}). Persons are administrators and legal representatives as recorded in the ONRC snapshot of 2 September 2026 (representatives are 7 percent of links); firms with no person in the register, 2 to 7 percent by year, are excluded, as are persons linked to more than 50 firms and addresses hosting more than 20 firms. Bunchers: 0--5\\% below the threshold; just above: 0--10\\% above.", r"\small", resize=False))
print("tables written:", sorted(os.listdir(T)))

# ---- revision tables ----
tr = pd.read_csv(f"{OUT}/rev_transition_placebo.csv").sort_values("year")
rows = [(int(r.year), "notch year" if r.year == 2023 else ("post-transition" if r.year == 2024 else "placebo"), f"{int(r.bunchers_n):,}", f"{r.bunchers_from_above:.1f}", f"{r.bunchers_from_120_200pct:.1f}", f"{int(r.controls_n):,}", f"{r.controls_from_above:.1f}", f"{r.ratio:.2f}") for _, r in tr.iterrows()]
w("transition", tab(["Year", "Status", "Firms 0--6\\% below", "\\% above \\euro{}500k in $t-1$", "\\% in 120--200\\% band in $t-1$", "Firms 14--20\\% below", "\\% above in $t-1$", "Ratio"], rows, "llrrrrrr",
    "Origin of firms just below \\euro{}500,000: share that was above \\euro{}500,000 the year before", "tab:transition", 
    "Positions relative to \\euro{}500,000 at the previous year-end rate in every year, whether or not it was a threshold. Ratio = bunchers' share from above divided by the comparison group's share.", placement="H"))
ag = pd.read_csv(f"{OUT}/rev_splitting_by_age.csv", index_col=0)
wts = ag.n_bunchers / ag.n_bunchers.sum()          # age-standardised to the bunchers' age mix
std = {m: ((ag[f"{m}_bunchers"] * wts).sum(), (ag[f"{m}_just_above"] * wts).sum()) for m in ("sib_new", "addr_new")}
rows = [(b, f"{int(r.n_bunchers):,}", f"{int(r.n_just_above):,}", f"{r.sib_new_bunchers:.2f}", f"{r.sib_new_just_above:.2f}", f"{r.addr_new_bunchers:.2f}", f"{r.addr_new_just_above:.2f}") for b, r in ag.iterrows()]
w("splitage", tab(["Firm age (years)", "Bunchers, $n$", "Just above, $n$", "Admin.\\ new firm: bunchers", "just above", "Same-address new firm: bunchers", "just above"], rows, "lrrrrrr",
    "Sibling-firm indicators by firm age, bunchers versus firms just above the threshold, pooled 2018--2023 (\\%)", "tab:splitage",
    f"Age = year minus year of registration in the trade register. Standardising the just-above group to the bunchers' age distribution gives {std['sib_new'][0]:.2f} versus {std['sib_new'][1]:.2f} (administrator measure, +{100*(std['sib_new'][0]/std['sib_new'][1]-1):.0f}\\%) and {std['addr_new'][0]:.2f} versus {std['addr_new'][1]:.2f} (address measure, +{100*(std['addr_new'][0]/std['addr_new'][1]-1):.0f}\\%)."))
print("revision tables written")

# ---- second revision: robustness table, economic quantities, fine-bin lei table ----
def lab(n): return n.replace("micro €", "in-year, €").replace("announced-for-2023 €", "announced, €").replace("next-year eligibility €", "year-end, €").replace(" (end-2024 rate)", "").replace(" (end-2015 rate)", "").replace("€", r"\euro{}")
lf = pd.read_csv(f"{OUT}/rev2_lei_modal_fine.csv")
rows = [(int(r.year), f"{int(r.thr_prev):,}", r.modal_5k_bin, int(r.firms_5k), f"{int(r.dist_5k_to_prev):+,}", f"{int(r.thr_cur - r.thr_prev):+,}") for _, r in lf.iterrows()]
w("lei", tab(["Year", "\\euro{}1M, prev.\\ rate (lei)", "Modal 5,000-lei bin", "Firms", "Bin centre $-$ threshold", "Current $-$ prev.\\ rate"], rows, "lrlrrr",
    "Location of the revenue spike in lei, 2018--2022", "tab:lei", "Modal 5,000-lei bin within 60,000 lei of either candidate threshold. The last column gives the lei value of \\euro{}1M at the current year-end rate minus its value at the previous year-end rate (the dotted line in Figure~\\ref{fig:lei}). At 1,000-lei resolution the modal bins hold only 16 to 31 firms and are noisier; they lie 2,000 to 5,000 lei below the previous-rate threshold in 2020--2022 and further below in 2018--2019. At 10,000-lei bins the 2020--2022 modes are unchanged, but in 2018 and 2019 a second cluster 45,000 lei lower (52 and 69 firms in the 4,615,000 bin, against 59 and 73 in the modal bin) becomes the mode.", r"\footnotesize", resize=False))
print("second-revision tables written")

# ---- third revision: block bootstrap column, elasticity appendix table ----
bb = pd.read_csv(f"{OUT}/rev3_block_bootstrap.csv"); rb = pd.read_csv(f"{OUT}/rev2_robustness.csv"); qt = pd.read_csv(f"{OUT}/rev2_quantities.csv")
m3 = rb.merge(qt[["notch", "B_over_N_pct", "b_quantile_corrected"]], on="notch").merge(bb[["notch", "block_boot_se"]], on="notch")
rows = [(lab(r.notch), f"{r.b_base:.2f}", f"{r.b_quantile_corrected:.2f}", "--" if pd.isna(r.b_pre_only) else f"{r.b_pre_only:.2f}", "--" if pd.isna(r.b_post_only) else f"{r.b_post_only:.2f}", f"{r.b_continuing:.2f}", f"{int(r.n_continuing):,}", f"{r.jackknife_se:.2f}") for _, r in m3.iterrows()]
w("robustextra", tab(["Notch", "$b$", "Quantile-corrected", "Pre-years only", "Post-years only", "Continuing firms", "$n$ continuing", "Jackknife SE"], rows, "lrrrrrrr",
    "Further robustness checks of the difference-in-bunching estimates", "tab:robustextra",
    "Quantile-corrected: control quantile shifted down by $B/N_t$. Pre/post: only control years before/after the treated year. Continuing: firms with positive revenue in $t-1$, $t$ and $t+1$. Jackknife SE over control years.", r"\small"))
el = pd.read_csv(f"{OUT}/rev3_elasticity.csv"); el = el[el.margin_basis == "median buncher margin"]
def fmt(x, nd=3): return "--" if (not isinstance(x, str) and pd.isna(x)) else (x if isinstance(x, str) else f"{float(x):.{nd}f}")
cens = lambda r: (not pd.isna(r.dz_hole_pct)) and r.dz_hole_pct >= 18
rows = [(lab(r.notch), f"{r.tau*100:.0f}\\%", f"{r.margin:.3f}", f"{r['dt']*100:+.2f}", f"{r.dz_from_b_pct:.2f}", fmt(r.e_from_b), "--" if pd.isna(r.dz_hole_pct) else ("$\\geq$18 (censored)" if cens(r) else f"{r.dz_hole_pct:.0f}"), "--" if cens(r) else fmt(r.e_from_hole, 2)) for _, r in el.iterrows()]
w("elasticity", tab(["Notch", "$\\tau$", "median buncher margin", "$\\Delta t$ (pp)", "$\\Delta z^*/z^*$ from $b$ (\\%)", "$e$ from $b$", "hole width (\\%)", "$e$ from hole"], rows, "lrrrrrrr",
    "Reduced-form elasticities under the Kleven--Waseem approximation, reported for completeness", "tab:elasticity",
    "Hole widths of 18\\% or more reach the edge of the $\\pm$20\\% window and are censored; no elasticity is computed from them. $\\tau$ for the year-end notches is the rate of the following year (1\\% in 2016 for the median buncher, in 2023, and in 2026 under Ordinance 89/2025). " +
    "$\\Delta t = 0.16 \\times \\text{margin} - \\tau$ is the change in the average tax rate on revenue at the notch for a firm with the median reported margin of bunchers; $e = (\\Delta z^*/z^*)^2 / (2\\Delta t/(1-\\tau))$. Two proxies for $\\Delta z^*/z^*$: $b$ with 1\\% bins, and the width above the notch at which the cumulative deficit offsets the excess (the hole), which is not reached before the window edge in most years. The proxies differ by three orders of magnitude and $\\Delta t \\le 0$ in the 3\\% years, which is why the text does not rely on these numbers.", r"\footnotesize", placement="H"))
print("third-revision tables written")

# ---- fourth revision: event study, group bunching, sector tables; split Table 1 handled in main.tex; narrower dib table ----
ev = pd.read_csv(f"{OUT}/rev4_margin_event_study.csv")
rows = []
for des, lab_ in [("2018: (500k,1M] moved to micro vs (1M,2M]", "2018 increase: (500k, 1M] vs (1M, 2M] on 2017 revenue"), ("2023: (500k,1M] lost micro vs (1M,2M]", "2023 cut: (500k, 1M] vs (1M, 2M] on 2022 revenue"), ("placebo: bands on 2019 revenue", "Placebo: same bands on 2019 revenue, no regime change")]:
    d = ev[ev.design == des]; rows.append((r"\multicolumn{7}{l}{\emph{" + lab_ + "}}",))
    for _, r in d.iterrows():
        rows.append((int(r.year), f"{r.micro_share_T:.0f} / {r.micro_share_C:.0f}", f"{100*r.median_margin_T:.2f}", f"{100*r.median_margin_C:.2f}", f"{100*r.DiD_median_margin:+.2f}", f"{100*r.DiD_mean_margin:+.2f}", f"{int(r.median_rev_T_keur):,} / {int(r.median_rev_C_keur):,}"))
w("eventstudy", tab(["Year", "Micro share T / C (\\%)", "Median margin T (\\%)", "Median margin C (\\%)", "DiD median (pp)", "DiD mean (pp)", "Median revenue T / C (k\\euro{})"], rows, "lllllll",
    "Reported pre-tax margins around regime switches induced by ceiling changes", "tab:eventstudy", 
    "Balanced panels of firms with positive revenue in every year shown. T = firms whose base-year revenue placed them in the band that changed regime; C = firms in the band above that did not. DiD = change in T minus change in C relative to the base year (2017, 2022, 2019). Margins are pre-tax profit over revenue, winsorised at $\\pm$1. The placebo shows the drift induced by selecting on base-year revenue alone.", r"\footnotesize", placement="H"))
gb = pd.read_csv(f"{OUT}/rev4_group_bunching.csv")
rows = [(int(r.year), f"{int(r.groups):,}", f"{int(r.groups_in_window):,}", f"{r.b_group_total:.2f}", f"{int(r.excess_groups)}", f"{r.firm_level_bunch_share_in_groups:.1f}", f"{r.firm_level_bunch_share_singletons:.1f}") for _, r in gb.iterrows()]
w("groups", tab(["Year", "Groups", "In window", "$b$", "Excess groups", "In groups (\\%)", "Single (\\%)"], rows, "lrrrrrr",
    "Bunching of combined revenue of firms sharing an administrator, and firm-level bunching inside groups", "tab:groups",
    "Groups = sets of 2--5 SRLs with one administrator; in window = groups within $\\pm$20\\% of the combined-revenue notch; $b$ = excess mass of combined revenue at \\euro{}500,000; last two columns = share of firms within 20\\% of that year's individual notch that sit in the 5\\% just below it, for firms in groups and for single firms. From 2024 the ceiling is tested on the combined revenue of linked enterprises. Combined revenue of each administrator's firms, window $\\pm$20\\% around \\euro{}500,000 at the previous year-end rate, controls = same-quantile density of combined revenue in 2019--2022 excluding years where the individual \\euro{}1M notch is within 25\\%.", r"\footnotesize", landscape=False, resize=False))
sc_ = pd.read_csv(f"{OUT}/rev4_sector.csv")
piv = sc_.pivot(index="name", columns="year", values="excess_share_pct"); pm = sc_.pivot(index="name", columns="year", values="median_margin_bunchers"); pn = sc_.pivot(index="name", columns="year", values="firms_in_window")
order = piv[2023].sort_values(ascending=False).index
rows = [(n, *[("--" if pd.isna(piv.loc[n, y]) else f"{piv.loc[n, y]:.1f}") for y in (2021, 2023, 2025)], "--" if pd.isna(pn.loc[n, 2023]) else f"{int(pn.loc[n, 2023]):,}", "--" if pd.isna(pm.loc[n, 2023]) else f"{pm.loc[n, 2023]:.2f}") for n in order]
w("sector", tab(["CAEN section", "2021 (\\euro{}1M)", "2023 (\\euro{}500k)", "2025 (\\euro{}250k)", "Firms in 2023 window", "Median margin of 2023 bunchers"], rows, "lrrrrr",
    "Excess mass by sector, in percent of firms within 20\\% of the notch", "tab:sector",
    "Difference-in-bunching within each CAEN section, matched at the section's own quantile, same control years as the pooled estimate; sections with fewer than 800 firms in the window omitted. Hospitality faced no revenue ceiling in 2023."))
# narrower main dib table: move control years to an appendix table
d = pd.read_csv(f"{OUT}/diff_in_bunching.csv"); c = pd.read_csv(f"{OUT}/diff_in_bunching_counts.csv"); m = d.merge(c[["notch", "excess_firms_5pct", "excess_share_5pct", "excess_firms_3pct", "excess_firms_8pct"]], on="notch")
rows = [(lab(r.notch), f"{r.location_lei/1e6:.3f}", f"{r.firms_in_window:,}", f"{r.b_diff:.2f} ({r.boot_se:.2f})", f"{r.missing_mass_above:.2f}", f"{r.excess_firms_5pct:,}", f"{r.excess_share_5pct:.1f}", (lambda lo, hi: f"{lo:,}--{hi:,}" if lo >= 0 else f"{lo:,} to {hi:,}")(min(r.excess_firms_3pct, r.excess_firms_5pct, r.excess_firms_8pct), max(r.excess_firms_3pct, r.excess_firms_5pct, r.excess_firms_8pct))) for _, r in m.iterrows()]
w("dib", tab(["Notch", "Location (M lei)", "Firms in window", "$b$ (SE)", "$m$", "Excess firms", "\\% of window", "Range over 3--8\\% regions"], rows, "llrrrrrr",
    "Difference-in-bunching estimates", "tab:dib",
    "Location = EUR threshold $\\times$ BNR rate at the close of the previous year (in-year notches) or of the same year (the 2015 year-end notch; the 2025 year-end notch at the end-2024 rate, the last rate firms could observe). Window $\\pm$20\\%, bins 1\\% of the location. Control years are listed in Appendix Table~\\ref{tab:controls}. $b$ = excess mass in the five bins below the notch in units of counterfactual firms per bin; $m$ = the same over the five bins above, negative meaning a deficit (a hole) and positive an excess; SE from 300 multinomial bootstrap draws. Excess firms = excess in the 5\\% region below the notch, with its range over 3\\% and 8\\% regions.", r"\footnotesize"))
print("fourth-revision tables written")

# ---- fifth revision ----
# control locations
cl = pd.read_csv(f"{OUT}/rev5_control_locations.csv"); cl = cl[cl.admissible]
rows = []
for notch, g in cl.groupby("notch", sort=False):
    cells = "; ".join(f"{int(r.control_year)}: {r.matched_revenue_lei/1e6:.2f}M ({r.distance_pct:.0f}\\%)" for _, r in g.iterrows())
    rows.append((lab(notch), cells))
w("controls", tab(["Notch", "Control year: matched revenue $L^*_c$ (distance to nearest notch in that year)"], rows, "lp{11.5cm}",
    "Admissible control years, matched locations and distance to the nearest notch", "tab:controls",
    "$L^*_c$ = revenue at the notch's quantile in the control year. Distance = $|n/L^*_c - 1|$ for the nearest known notch $n$ of that year (micro ceiling, future ceiling, \\euro{}60,000 boundary or VAT threshold); admissible if above 25\\%. The VAT threshold is the one in force at the year-end (300,000 lei for 2018; for 2025 both 300,000 and 395,000 lei). The closest cases are 26--34\\%.", r"\footnotesize"))
# 60k boundary
b60 = pd.read_csv(f"{OUT}/rev5_60k_boundary.csv")
rows = [(int(r.year), f"{int(r.eur60k_lei):,}", "300,000 (to Aug.\\ 2025)" if r.year == 2025 else "300,000", f"{r.b_at_60k:.2f}", f"{r.b_at_300k:.2f}", r.modal_2k_bin_250_450k, f"{int(r.modal_count):,} / {int(r.median_count):,}") for _, r in b60.iterrows()]
w("boundary60k", tab(["Year", "\\euro{}60,000 in lei", "VAT threshold (lei)", "$b$ at \\euro{}60,000", "$b$ at 300,000", "Modal 2,000-lei bin, 250--450k", "Firms in modal / median bin"], rows, "lrrrrlr",
    "The 1\\%/3\\% rate boundary at \\euro{}60,000 and the VAT threshold, 2023--2025", "tab:boundary60k",
    "Polynomial excess mass, 1,500-lei bins, window $\\pm$30\\%. In 2023 no rate boundary existed; in 2024 the boundary and the VAT threshold lie 1,500 lei apart; in 2025 the VAT threshold moved to 395,000 lei on 1 September."))
print("fifth-revision tables written")


# ---- sixth revision: contemporaneous placebos ----
ec = pd.read_csv(f"{OUT}/rev6_event_study_contemp.csv")
_fs = pd.read_csv(f"{OUT}/rev7_did_firststage.csv"); nTC = {d_: f"{int(g.nT.iloc[0]):,}/{int(g.nC.iloc[0]):,}" for d_, g in _fs[_fs.control == "control (1.0,1.2]"].groupby("design")}
rows = []
for lab_, key in (("2018 entry: bands on 2016--2017 average revenue, cut-off \\euro{}1M; placebos at \\euro{}1.5M and \\euro{}2M", "2018 entry"), ("2023 exit: bands on 2021--2022 average revenue, cut-off \\euro{}1M; placebos at \\euro{}1.5M and \\euro{}2M", "2023 exit")):
    rows.append((r"\multicolumn{6}{l}{\emph{" + lab_ + "}}",))
    for _, r in ec[ec.event == key].iterrows():
        f = lambda v, se: ("0.00" if r.horizon == 0 else f"{v:+.2f} ({se:.2f})")
        rows.append((int(r.year), f"{int(r.horizon):+d}", f(r.raw_DiD_pp, r.raw_se_pp), f"{r.placebo_1_5M_pp:+.2f}", f"{r.placebo_2M_pp:+.2f}", f(r.corrected_pp, r.corrected_se_pp)))
em = pd.read_csv(f"{OUT}/rev9_event_study_means.csv").set_index(["event", "year"])
rows2 = []
for _, r in ec.iterrows():
    f = lambda v, se: ("0.00" if r.horizon == 0 else f"{v:+.2f} ({se:.2f})"); m_ = em.loc[(r.event, r.year)]
    rows2.append((int(r.year), f"{int(r.horizon):+d}", f(r.raw_DiD_pp, r.raw_se_pp), f"{r.placebo_1_5M_pp:+.2f}", f"{r.placebo_2M_pp:+.2f}", f(r.corrected_pp, r.corrected_se_pp), f(m_.raw_mean_DiD_pp, m_.raw_se_pp), f(m_.corrected_pp, m_.corrected_se_pp)))
rows = []
for des in ("2018 entry", "2023 exit"):
    rows.append((r"\multicolumn{8}{l}{\emph{" + ("2018 entry: bands on 2016--2017 average revenue, cut-off \\euro{}1M; placebos at \\euro{}1.5M and \\euro{}2M" if des == "2018 entry" else "2023 exit: bands on 2021--2022 average revenue, cut-off \\euro{}1M; placebos at \\euro{}1.5M and \\euro{}2M") + "}}",))
    rows += [rw for rw, (_, r) in zip(rows2, ec.iterrows()) if r.event == des]
w("eventnarrow", tab(["Year", "Horizon", "DiD, median margin, pp (SE)", "Placebo at \\euro{}1.5M", "Placebo at \\euro{}2M", "Corrected, pp (SE)", "DiD, mean margin, pp (SE)", "Corrected mean, pp (SE)"], rows, "llllllll",
    "Reported margins around regime switches: narrowed bands with contemporaneous placebos", "tab:eventnarrow",
    f"Balanced panels. Treated band: two-year average revenue in (0.8, 1.0] $\\times$ the cut-off; control band: (1.0, 1.2] $\\times$ the cut-off; DiD = change in the treated band's median (or mean, winsorised at $\\pm$1) pre-tax margin minus the change in the control band's, relative to the base year. Placebos: the same construction at cut-offs of \\euro{{}}1.5M and \\euro{{}}2M in the same base year, where no regime changed; the placebo columns shown are for medians. Corrected = DiD minus the mean of the two placebos. SE from 200 bootstrap draws over firms. Firms: {nTC["2018 entry"]} treated/control in 2018, {nTC["2023 exit"]} in 2023; placebo designs 2,200--4,800 per band.", r"\footnotesize"))
print("sixth-revision table written")


# ---- seventh revision ----
cb = pd.read_csv(f"{OUT}/rev7_count_based.csv"); cbp = pd.read_csv(f"{OUT}/rev7_count_based_placebo.csv")
d0 = pd.read_csv(f"{OUT}/diff_in_bunching.csv").set_index("notch")
rows = [(lab(r.notch), f"{r.b_count:.2f}", f"{int(r.excess_5below):,}", f"{int(r.deficit_5above):+,}", f"{int(r.deficit_20above):+,}", f"{int(r.diff_5to20below):+,}", f"{int(r.net_window):+,}", f"{100*r.net_window/d0.loc[r.notch,'firms_in_window']:.1f}") for _, r in cb.iterrows()]
w("countbased", tab(["Notch", "$b$, count-based", "Excess, 5 bins below", "5 bins above", "5--20\\% above", "5--20\\% below", "Net, whole window", "Net, \\% of window"], rows, "lrrrrrrr",
    "Count-based difference-in-bunching: firms relative to the same-quantile counterfactual scaled to the year's filers", "tab:countbased",
    f"Each bin is a share of all firms with positive revenue in the year rather than of the window, so the counterfactual is not forced to integrate to the treated total. Columns give treated minus counterfactual in firms. At {len(cbp)} placebo locations the net window difference has mean {cbp.net_pct_of_window.mean():.1f}\\% of the window, standard deviation {cbp.net_pct_of_window.std():.1f} and 95th percentile of the absolute value {cbp.net_pct_of_window.abs().quantile(.95):.1f}; the count-based $b$ has standard deviation {cbp.b_count.std():.2f} and maximum {cbp.b_count.abs().max():.2f}.", r"\footnotesize"))
fs = pd.read_csv(f"{OUT}/rev7_did_firststage.csv"); fa = pd.read_csv(f"{OUT}/rev8_firststage_anaf.csv"); em9 = pd.read_csv(f"{OUT}/rev9_event_study_means.csv").set_index(["event", "year"])
rows = []
for des, base in (("2018 entry", 2017), ("2023 exit", 2022)):
    for ctrl in ("control (1.0,1.2]", "control (1.2,1.5]"):
        g = fs[(fs.design == des) & (fs.control == ctrl)]; rows.append((r"\multicolumn{7}{l}{\emph{" + des + ", " + ctrl.replace("control ", "control band ") + r" $\times$ \euro{}1M}}",))
        for _, r in g.iterrows():
            mm = em9.loc[(des, int(r.year))] if (des, int(r.year)) in em9.index else None
            ps = ("--" if (mm is None or pd.isna(mm.per_switch_pp if ctrl == "control (1.0,1.2]" else mm.per_switch_wide_pp)) else f"{(mm.per_switch_pp if ctrl == 'control (1.0,1.2]' else mm.per_switch_wide_pp):+.2f}") if des == "2018 entry" else "--"
            rows.append((int(r.year), f"{r.micro_T:.1f}", f"{r.micro_C:.1f}", f"{r.first_stage_pp:+.1f}", f"{r.DiD_pp:+.2f}", "--" if mm is None or r.year == 2017 else f"{(mm.raw_mean_DiD_pp if ctrl == 'control (1.0,1.2]' else mm.wide_control_DiD_pp):+.2f}", f"{int(r.nT):,} / {int(r.nC):,}"))
        if des == "2023 exit":
            a = fa[fa.control == ctrl]
            for snap, yr in (("Aug 2023", 2023), ("Jun 2024", 2024)):
                t = a[(a.group == "treated") & (a.snapshot == snap)].iloc[0]; c = a[(a.group == "control") & (a.snapshot == snap)].iloc[0]
                rows.append((f"{yr}, ANAF flag", f"{t.anaf_micro_pct:.1f}", f"{c.anaf_micro_pct:.1f}", "--", "--", "--", f"{int(t.n):,} / {int(c.n):,}"))
w("firststage", tab(["Year", "Micro share, treated (\\%)", "Micro share, control (\\%)", "First stage (pp)", "DiD, median margin (pp)", "DiD, mean margin (pp)", "$n$ T / C"], rows, "lrrrrrr",
    "Inferred-share first stage, for reference (not used for scaling)", "tab:firststage",
    "Micro share = share of the band inferred from the statements to be on the revenue tax that year; the rows marked ANAF flag give instead the share registered for the micro-enterprise tax in the ANAF registry snapshots of 31 August 2023 and June 2024. First stage = change in the treated band's micro share minus the control band's, relative to the base year. The inferred share is shown for reference only: because the inference reads a profit-tax firm with a margin of 6 to 19 percent as a micro-enterprise, it misclassifies 13 to 22 percent of legally ineligible firms and moves with the outcome; the first stage used for scaling is on legal eligibility, Table C.14 of the paper. Bands on two-year average revenue: treated (0.8, 1.0] $\\times$ \\euro{}1M throughout. First-stage figures are computed from unrounded shares.", r"\footnotesize", placement="H"))
fi = pd.read_csv(f"{OUT}/rev9_fiscal_anaf.csv")
rows = [(r.band_eur, f"{int(r.firms):,}", f"{int(r.micro_firms):,}", f"{r.micro_tax_paid_mlei:,.0f}", f"{r.profit_tax_if_16pct_mlei:,.0f}", f"{r.gap_mlei:,.0f}", f"{r.gap_share:.0f}", f"{int(r.profit_firms):,}", f"{r.profit_tax_paid_mlei:,.0f}") for _, r in fi.iterrows()]
w("fiscal", tab(["Revenue band (\\euro{}, prev.\\ rate)", "Firms", "Micro firms", "Micro tax paid", "16\\% of their profit", "Gap", "Gap share (\\%)", "Profit-tax firms", "Profit tax paid"], rows, "lrrrrrrrr",
    "Fiscal magnitudes in 2023, million lei: micro-enterprise tax paid against 16 percent of reported pre-tax profit, by revenue band", "tab:fiscal",
    "Micro firms are those registered for the micro-enterprise tax in the ANAF registry of 31 August 2023, profit-tax firms those registered for profit tax; firms above \\euro{}500,000 registered as micro-enterprises are in-year crossers, taxed on revenue until the quarter of crossing and on profit after it, and their tax paid includes both, as are hospitality firms, which faced no ceiling in 2023. Profit at 16\\% uses reported pre-tax profit floored at zero and is an upper bound, since Section~\\ref{sec:base} shows the mean margin of the band moved off the revenue base in 2023 fell by \\exitMeanRelLow{} to \\exitMeanRelHigh{} percent of its level (an intention-to-treat effect on that band). The gap is the static revenue difference; the share column is each band's share of the total gap.", r"\footnotesize"))
m3 = pd.read_csv(f"{OUT}/rev7_margins_3pct.csv"); b_ = m3[m3.group == "bunchers"].set_index("year"); a_ = m3[m3.group == "just_above"].set_index("year")
ml = pd.read_csv(f"{OUT}/rev8_margins_lagged.csv"); bl = ml[ml.group == "bunchers"].set_index("year"); al = ml[ml.group == "just_above"].set_index("year")
def lagv(tbl, y, col, fmt): return "--" if y not in tbl.index else fmt(tbl.loc[y, col])
rows = [(y, f"{b_.loc[y,'median_margin']:.3f}", f"{a_.loc[y,'median_margin']:.3f}", lagv(bl, y, "median_margin_lag", lambda v: f"{v:.3f}"), lagv(al, y, "median_margin_lag", lambda v: f"{v:.3f}"),
         f"{b_.loc[y,'share_margin_gt_18_75' if y in (2014, 2015, 2024, 2025) else 'share_margin_gt_6_25']:.0f}", lagv(bl, y, "share_lag_gt_cut", lambda v: f"{v:.0f}"), lagv(al, y, "share_lag_gt_cut", lambda v: f"{v:.0f}"), f"{b_.loc[y,'median_rate_paid_by_micro']:.1f}") for y in range(2014, 2026)]
w("margins", tab(["Year", "Median margin $t$: bunchers", "just above", "Median margin $t-1$: bunchers", "just above", "Bunchers above break-even, $t$ (\\%)", "Above break-even, $t-1$: bunchers (\\%)", "just above (\\%)", "Rate paid (\\%)"], rows, "lrrrrrrrr",
    "Pre-tax profit margins by position relative to the ceiling, in the notch year and the year before", "tab:margins",
    "Bunchers: 0--5\\% below the ceiling in year $t$; just above: 0--10\\% above. Break-even margin: 6.25\\% where the rate at the ceiling was 1\\% and 18.75\\% where it was 3\\% (2014, 2015, 2024, 2025). Margins in $t-1$ are for the same firms one year earlier, when firms just above had not yet crossed in-year. Last column: median of accrued tax over revenue among bunchers inferred to be on the revenue tax; in 2016 the rate depended on headcount and the median buncher paid 1\\%.", r"\footnotesize"))
print("seventh-revision tables written")

# ---- eighth revision ----
dm = pd.read_csv(f"{OUT}/rev9_dib_by_margin3.csv"); G = {g: dm[dm.group == g].set_index("notch") for g in ("gain", "low positive", "loss")}
rows = [(lab(n), f"{G['gain'].loc[n,'cut_pct']:.2f}", *[x for g in ("gain", "low positive", "loss") for x in (f"{G[g].loc[n,'b']:.2f} ({G[g].loc[n,'se']:.2f})", f"{G[g].loc[n,'excess_pct_of_window']:.1f}")]) for n in G["gain"].index]
sh = {g: f"{G[g].group_share_of_year.min():.0f}--{G[g].group_share_of_year.max():.0f}" for g in G}
w("dibmargin", tab(["Notch", "Break-even (\\%)", "Gain: $b$ (SE)", "excess, \\% of window", "Low positive: $b$ (SE)", "excess, \\% of window", "Loss: $b$ (SE)", "excess, \\% of window"], rows, "lrrrrrrr",
    "Difference-in-bunching within groups defined by the margin reported in $t-1$", "tab:dibmargin",
    f"Gain: firms whose margin in $t-1$ exceeded the break-even margin for the rate at the ceiling ({sh['gain']}\\% of firms with a $t-1$ statement, by year); low positive: margin in $t-1$ above zero and at or below break-even ({sh['low positive']}\\%); loss: margin in $t-1$ at or below zero ({sh['loss']}\\%). Firms without a $t-1$ statement are excluded. Control-year groups are formed by the same $t-1$ margin rule at the treated year's break-even, so the shape assumption is made within group; each group is matched at its own quantile in the same control years as the pooled estimate, except 2014, which has no prior-year statement and is dropped. SE from 2,000 multinomial bootstrap draws.", r"\footnotesize"))
wc = pd.read_csv(f"{OUT}/rev8_window_counts.csv").set_index("notch")
bb = pd.read_csv(f"{OUT}/rev3_block_bootstrap.csv"); rb = pd.read_csv(f"{OUT}/rev2_robustness.csv"); qt = pd.read_csv(f"{OUT}/rev2_quantities.csv")
m8 = rb.merge(qt[["notch", "B_over_N_pct"]], on="notch").merge(bb[["notch", "block_boot_se"]], on="notch")
rows = [(lab(r.notch), f"{r.b_base:.2f}", f"{r.block_boot_se:.2f}", f"{r.b_win10:.2f}", f"{r.b_win30:.2f}", f"{int(wc.loc[r.notch,'excess_win10']):,} / {int(wc.loc[r.notch,'excess_win20']):,} / {int(wc.loc[r.notch,'excess_win30']):,}", (f"{r.b_loo_min:.2f}--{r.b_loo_max:.2f}" if r.b_loo_min >= 0 else f"{r.b_loo_min:.2f} to {r.b_loo_max:.2f}"), f"{r.B_over_N_pct:.2f}") for _, r in m8.iterrows()]
w("robust", tab(["Notch", "$b$", "Block-bootstrap SE", "$b$, window $\\pm$10\\%", "$\\pm$30\\%", "Excess firms, window $\\pm$10 / 20 / 30\\%", "Leave-one-out range", "$B/N_t$ (\\%)"], rows, "lrrrrrrr",
    "Robustness of the difference-in-bunching estimates", "tab:robust",
    "Baseline: window $\\pm$20\\%, all admissible control years. Block-bootstrap SE: control years resampled with replacement and treated bin counts resampled, 500 draws. Excess firms: treated minus counterfactual firms in the 5\\% region below the notch when shares are normalised within each window. Leave-one-out: range of $b$ dropping one control year at a time. $B/N_t$: excess firms in the 5\\% region as a share of all filers with positive revenue in year $t$. Further checks in Appendix Table~\\ref{tab:robustextra}.", r"\footnotesize"))
cw = pd.read_csv(f"{OUT}/rev8_count_window50.csv")
sl = ["-50..-20", "-20..-5", "-5..0", "0..10", "10..20", "20..30", "30..40", "40..50"]
rows = [(lab(r.notch), *[f"{int(r[k]):+,} ({r[k + ' %']:+.0f})" for k in sl]) for _, r in cw.iterrows()]
w("countwide", tab(["Notch"] + [k.replace("..", " to ") + "\\%" for k in sl], rows, "l" + "r" * len(sl),
    "Count-based differences by distance from the notch, window $\\pm$50\\%", "tab:countwide", 
    "Treated minus same-quantile counterfactual firms in each slice, with the difference as a percent of the counterfactual firms in the slice in parentheses. Counterfactual scaled to the year's filers; control years as in the baseline, some of which have another notch inside the wider window.", r"\footnotesize", placement="H"))
gs = pd.read_csv(f"{OUT}/rev8_growth_below_summary.csv"); gs.columns = ["year", "type"] + list(gs.columns[2:])
rows = []
for y in sorted(gs.year.unique()):
    n = gs[(gs.year == y) & (gs.type == "notch")].iloc[0]; c = gs[(gs.year == y) & (gs.type != "notch")]
    c = c.iloc[0] if len(c) else None
    rows.append((int(y), f"{n.growth_5_20:+.1f}", "--" if c is None else f"{c.growth_5_20:+.1f}", f"{n.cross_5_20:.1f}", "--" if c is None else f"{c.cross_5_20:.1f}", f"{n.diff_5_20_minus_20_35:+.1f}", "--" if c is None else f"{c.diff_5_20_minus_20_35:+.1f}", f"{n.growth_0_5:+.1f}", "--" if c is None else f"{c.growth_0_5:+.1f}"))
w("growth", tab(["Year", "Median growth, 5--20\\% below: notch", "controls", "Share crossing next year's notch: notch", "controls", "Growth gap, 5--20\\% minus 20--35\\% below: notch", "controls", "Median growth, 0--5\\% below: notch", "controls"], rows, "lrrrrrrrr",
    "Revenue growth from $t$ to $t+1$ of firms below the ceiling in notch years and in control years", "tab:growth",
    "Years in which the ceiling was unchanged in $t+1$. Bands are defined relative to the notch location in $t$; in control years, relative to the same quantile. Growth = revenue in $t+1$ over revenue in $t$, minus one, in percent, median over firms with positive revenue in both years. Crossing = revenue in $t+1$ above the in-year notch of $t+1$ (in control years, above the same quantile of $t+1$). Controls: mean over admissible control years whose following year is also notch-free at the matched location.", r"\footnotesize"))
b6 = pd.read_csv(f"{OUT}/rev8_60k_by_regime.csv")
rows = [(r.group, f"{int(r.firms_280_320k):,}", f"{int(r.bin_296_298k):,}", f"{int(r.bin_298_300k):,}", f"{r.reference_mean_per_bin:.0f}", f"{100*r.excess_296_298:+.0f}", f"{100*r.excess_298_300:+.0f}") for _, r in b6.iterrows()]
w("boundary60kregime", tab(["Group in 2025", "Firms, 280--320k lei", "296--298k", "298--300k", "Reference per bin", "Excess 296--298k (\\%)", "Excess 298--300k (\\%)"], rows, "lrrrrrr",
    "The 296--300k lei spike in 2025 revenue by tax regime and listed activity", "tab:boundary60kregime",
    "2,000-lei bins. Reference = mean firms per bin over 288--296k and 300--308k. Micro = inferred from the statements to be on the revenue tax; listed activity = CAEN codes taxed at 3\\% regardless of revenue (software, hospitality, legal, medical). The \\euro{}60,000 boundary at the end-2024 rate is 298,446 lei; the VAT threshold was 300,000 lei until 31 August 2025.", r"\footnotesize"))
h15 = pd.read_csv(f"{OUT}/rev8_2015_yearend_margins.csv")
rows = [(int(r.year), r.band.replace("%", "\\%").replace("-", "--", 1), f"{int(r.n):,}", f"{r.median_margin:.3f}", f"{r.share_margin_lt_6_25:.0f}", f"{r.share_margin_lt_18_75:.0f}") for _, r in h15.iterrows()]
w("yearend2015", tab(["Year", "Band", "Firms", "Median margin", "Margin $<$ 6.25\\% (\\%)", "Margin $<$ 18.75\\% (\\%)"], rows, "llrrrr",
    "Margins around the \\euro{}100,000 ceiling for 2016 status, tested on 2015 revenue", "tab:yearend2015",
    "Bands relative to \\euro{}100,000 at the end-2015 rate, 452,450 lei, in 2015 and to the same quantile of the 2014 and 2016 distributions. In 2016 the location coincides with that year's in-year notch.", r"\footnotesize", placement="H"))
print("eighth-revision tables written")

# ---- ninth revision: escape table ----
es = pd.read_csv(f"{OUT}/rev9_escape_2015.csv")
rows = [(r.cohort.replace("->", r"$\rightarrow$"), r.band.replace("%", "\\%").replace("-", "--", 1), f"{int(r.n_next):,}", f"{r.next_micro_pct:.0f}", f"{r.next_profit_pct:.0f}", f"{r.next_notax_pct:.0f}", f"{r.next_tax_over_rev_pct:.2f}", f"{r.next_rev_growth_pct:+.1f}", f"{r.next_below_location_pct:.0f}") for _, r in es.iterrows()]
w("escape2015", tab(["Cohort", "Band in $t$", "Firms", "Micro (\\%)", "Profit tax (\\%)", "No tax (\\%)", "Tax/rev.\\ (\\%)", "Growth (\\%)", "Below (\\%)"], rows, "llrrrrrrr",
    "Firms on either side of the \\euro{}100,000 ceiling for 2016 status, followed into the next year", "tab:escape2015",
    "Columns: firms observed in $t+1$; shares showing the micro, profit-tax and no-tax patterns in $t+1$; median tax over revenue in $t+1$; median revenue growth; share below the band's reference value in $t+1$. Bands relative to \\euro{}100,000 at the end-2015 rate, 452,450 lei, on 2015 revenue; the 2014 and 2017 cohorts take the same quantile of their year's distribution, where no ceiling applied. Regime patterns inferred from the statements of $t+1$. Growth = revenue in $t+1$ over revenue in $t$, minus one; below the location = share whose $t+1$ revenue is below the band's reference value.", r"\scriptsize", landscape=False, resize=False))
print("ninth-revision tables written")

# ---- tenth revision: exclusion-distance sweep ----
sw = pd.read_csv(f"{OUT}/rev10_exclusion_sweep.csv"); cuts = [25, 35, 50, 75]
rows = []
for notch in sw.notch.unique():
    g = sw[sw.notch == notch].set_index("cutoff_pct")
    rows.append((lab(notch), *[("--" if pd.isna(g.loc[c, "b"]) else f"{g.loc[c, 'b']:.2f}") for c in cuts], " / ".join(str(int(g.loc[c, "n_controls"])) for c in cuts)))
w("sweep", tab(["Notch", "$b$ at 25\\%", "35\\%", "50\\%", "75\\%", "Controls at 25 / 35 / 50 / 75\\%"], rows, "lrrrrr",
    "Difference-in-bunching estimates under stricter admissibility rules", "tab:sweep",
    "A control year is admissible if no known notch lies within the stated distance of the revenue at the notch's quantile in that year. Window $\\pm$20\\%, bins 1\\% of the location, five bins below the notch. `--': no admissible control year. At 75\\% the 2018--2022 notches keep only 2014--2016 and 2025 as controls.", r"\footnotesize"))
print("tenth-revision tables written")

# ---- eleventh revision: legal first stage, attrition, surplus origin, 2015 spike by headcount ----
B11 = pd.read_csv(f"{OUT}/rev11_firststage_legal_attrition.csv")
rows = []
for des in ("2018 entry", "2018 entry, wide control", "2023 exit", "2023 exit, wide control"):
    g = B11[B11.design == des]; base = g[g.horizon == 0].year.iloc[0]
    rows.append((r"\multicolumn{10}{l}{\emph{" + des.replace("2018 entry", "2018 entry, base 2017").replace("2023 exit", "2023 exit, base 2022").replace(", wide control", "; control band (1.2, 1.5] $\\times$ \\euro{}1M") + ("" if "wide" in des else "; control band (1.0, 1.2] $\\times$ \\euro{}1M") + "}}",))
    for _, r in g.iterrows():
        z = r.year == base
        rows.append((int(r.year), f"{r.eligible_T:.0f}", f"{r.eligible_C:.0f}", f"{r.inferred_micro_among_ineligible_T:.0f}", "0" if z else f"{r.fs_legal_pp:+.0f}", "0" if z else f"{r.fs_inferred_pp:+.0f}",
                     "0" if z else f"{r.did_median_bal:+.2f} / {r.did_mean_bal:+.2f}", "--" if pd.isna(r.did_mean_rebased) else f"{r.did_mean_rebased:+.2f} / {r.did_mean_lintrend:+.2f}", "--" if pd.isna(r.per_switch_legal_mean) else f"{r.per_switch_legal_mean:+.2f} / {r.per_switch_rebased_mean:+.2f} / {r.per_switch_lintrend_mean:+.2f}", f"{int(r.nT_bal):,} / {int(r.nC_bal):,}"))
w("firststagelegal", tab(["Year", "Eligible, T (\\%)", "Eligible, C (\\%)", "Inferred micro among ineligible T (\\%)", "First stage, eligibility (pp)", "First stage, inference (pp)", "DiD median / mean (pp)", "DiD mean: re-based / linear trend", "Per switch on means: raw / re-based / trend (pp)", "$n$ T / C"], rows, "lrrrrrrrrr",
    "First stage on legal eligibility and per-switch effects", "tab:firststagelegal",
    "Eligible = revenue in $t-1$ below the ceiling for $t$ at the end-$(t-1)$ rate, the year-end test of the law; the micro-enterprise regime was mandatory for eligible firms until 2022 (opt-out for capital above 45,000 lei with two employees). Inferred micro among ineligible = share of legally ineligible firms whose tax pattern the accounts-based inference reads as micro-enterprise, the classifier's false-positive rate. First stage = change in T minus change in C relative to the base year, in eligibility and in the inferred share. DiDs are normalised to zero in the base year, so a negative pre-period DiD means the treated band was rising relative to the control into the base year. Re-based = DiD minus the mean of the two pre-period DiDs, which measures the change against the pre-period average and treats the base year as a dip or peak induced by assigning bands on base-year revenue. Linear trend = DiD minus a linear trend fitted through the pre-period and base-year DiDs and extrapolated to the horizon. The two bracket the estimate. Per switch = mean-margin DiD divided by the eligibility first stage, a Wald ratio, shown for post-treatment years only; it is per eligible firm, since eligibility is not take-up (opt-out for capital above 45,000 lei with two employees from April 2018). A Wald ratio on medians does not identify an effect for switchers, so medians are reported as intention-to-treat only. Balanced panels as in Table~\\ref{tab:eventnarrow}.", r"\footnotesize"))
rows = []
for des in ("2018 entry", "2023 exit"):
    g = B11[B11.design == des]; base = g[g.horizon == 0].year.iloc[0]
    rows.append((r"\multicolumn{8}{l}{\emph{" + des + ", control band (1.0, 1.2] $\\times$ \\euro{}1M}}",))
    for _, r in g.iterrows():
        z = r.year == base
        rows.append((int(r.year), f"{r.survival_T:.1f}", f"{r.survival_C:.1f}", "0" if z else f"{r.did_median_bal:+.2f}", "0" if z else f"{r.did_median_unbal:+.2f}", "0" if z else f"{r.did_mean_bal:+.2f}", "0" if z else f"{r.did_mean_unbal:+.2f}", "--" if z else f"[{r.lee_lower:+.2f}, {r.lee_upper:+.2f}] ({r.lee_trim_pct:.1f})"))
w("attrition", tab(["Year", "Filing, T (\\%)", "Filing, C (\\%)", "DiD median, balanced", "unbalanced", "DiD mean, balanced", "unbalanced", "Lee bounds on mean DiD (trim \\%)"], rows, "lrrrrrrr",
    "Attrition and unbalanced estimates in the margin design", "tab:attrition",
    "Filing = share of the firms in the base-year band (two-year average revenue in the band, no balance requirement) with positive revenue in the year. Unbalanced = DiD computed on whoever files in each year, relative to the full base-year band. Lee bounds trim the band with the higher filing rate by the difference in filing rates (in parentheses, percent) from the top and from the bottom of its margin distribution; the bounds are on the unbalanced mean-margin DiD. Positive-revenue filing is lower in years whose statement file was an early upload (2021, 2023, 2025).", r"\footnotesize"))
SO = pd.read_csv(f"{OUT}/rev11_surplus_origin.csv")
rows = [(lab(r.notch), f"{int(r.n_region):,}", f"{int(r.cf_region):,}", f"{r.surplus_total:+,.0f}", f"{r.surplus_new_firm:+,.0f}", f"{r.surplus_no_prior_statement:+,.0f}", f"{r.surplus_from_above:+,.0f}", f"{r.surplus_in_band:+,.0f}", f"{r.surplus_from_below:+,.0f}",
         "--" if pd.isna(r.survive_treated) else f"{r.survive_treated:.1f} / {r.survive_control:.1f}") for _, r in SO.iterrows()]
w("surplusorigin", tab(["Notch", "Firms 0--20\\% below", "Counterfactual", "Surplus", "New firm", "No $t-1$ statement", "From above", "In band in $t-1$", "From below", "Filing in $t+1$, T / C (\\%)"], rows, "lrrrrrrrrr",
    "Where the firms in surplus below the notch come from: position in $t-1$, treated year against same-quantile control years", "tab:surplusorigin",
    "Count-based: each firm in the 20\\% below the notch in year $t$ is classified by its revenue in $t-1$ relative to the notch location (above it; already in the 20\\% band; more than 20\\% below), or as a new firm (registered in $t-1$ or $t$, no $t-1$ statement) or an older firm without a $t-1$ statement. The counterfactual count per category is the control years' share of all filers in the same-quantile band and category, scaled to the treated year's filers, as in Table~\\ref{tab:countbased}; surplus = treated minus counterfactual, in firms. 2014 is excluded as treated and control year (no 2013 statements). Firms without a $t-1$ statement are over-represented in 2022 and 2024 because the 2021 and 2023 files were early uploads; filing in $t+1$ is affected the same way in 2020 and 2024.", r"\footnotesize"))
H15 = pd.read_csv(f"{OUT}/rev11_yearend2015_headcount.csv")
rows = []
for _, r in H15.iterrows():
    e15 = r.year == 2015
    rows.append((int(r.year), r.band.replace("%", "\\%").replace("-", "--", 1), f"{int(r.n):,}", f"{r.turnover_below_location_pct:.0f}",
                 *(["--"] * 5 if not e15 else [f"{r['share_emp0']:.0f} / {r['share_emp1']:.0f} / {r['share_emp2+']:.0f}", f"{r['below_breakeven_emp0']:.0f}", f"{r['below_breakeven_emp1']:.0f}", f"{r['below_breakeven_emp2+']:.0f}", f"{r.below_own_breakeven_pct:.0f}"])))
w("yearend2015emp", tab(["Year", "Band", "Firms", "Turnover below location (\\%)", "2014 headcount 0 / 1 / 2+ (\\% of band)", "Below break-even: 0 emp.\\ (18.75\\%)", "1 emp.\\ (12.5\\%)", "2+ emp.\\ (6.25\\%)", "Below own break-even (\\%)"], rows, "llrrrrrrr",
    "The 2015 year-end spike by 2014 headcount, and the Article 53 check", "tab:yearend2015emp",
    "Bands relative to \\euro{}100,000 at the end-2015 rate, 452,450 lei, on 2015 revenue, and to the same quantile of the 2014 distribution. Turnover below location = share of firms whose net turnover (the closer proxy for the Article 53 taxable base) is below the location although total revenue is in the band. The 2016 rate was 3, 2 or 1 percent for firms with 0, 1 or at least 2 employees, so the break-even margin against a 16 percent profit tax was 18.75, 12.5 or 6.25 percent; the headcount columns use the firm's 2014 headcount (blank = 0) and its 2015 margin. Firms without a 2014 statement (7\\% of each band) are omitted from the break-even columns.", r"\footnotesize"))
SP = pd.read_csv(f"{OUT}/rev11_surplus_origin_placebo.csv"); SOn = pd.read_csv(f"{OUT}/rev11_surplus_origin.csv").set_index("year")
rows = []
for y in sorted(SP.year.unique()):
    g = SP[SP.year == y].set_index("mult"); n_ = SOn.loc[y] if y in SOn.index else None
    cell = lambda m, c: ("--" if m not in g.index else f"{g.loc[m, c]:+.1f}")
    rows.append((int(y), "--" if n_ is None else f"{n_.surplus_total_pct:+.1f}", "--" if n_ is None else f"{n_.surplus_from_below_pct:+.1f}", cell(1.5, "surplus_total_pct"), cell(1.5, "surplus_from_below_pct"), cell(2.0, "surplus_total_pct"), cell(2.0, "surplus_from_below_pct")))
w("surplusplacebo", tab(["Year", "Notch: total surplus (\\%)", "from below (\\%)", "1.5 $\\times$ ceiling: total", "from below", "2 $\\times$ ceiling: total", "from below"], rows, "lrrrrrr",
    "The surplus decomposition at the notch and at placebo locations, percent of the counterfactual region", "tab:surplusplacebo",
    "Same construction as Table~\\ref{tab:surplusorigin}, at the notch and at 1.5 and 2 times each year's ceiling where those points are at least 25\\% from any notch and have at least three control years. Total surplus = treated minus counterfactual firms in the 20\\% below the location, as a percent of the counterfactual; from below = the part of that surplus made up of firms that were more than 20\\% below the location in $t-1$. 2014 is excluded (no 2013 statements).", r"\footnotesize"))
print("eleventh-revision tables written")

# ---- numbers.tex: macros for figures quoted in the text, so prose and tables cannot drift apart ----
def macro(name, val): return f"\\newcommand{{\\{name}}}{{{val}}}"
nums = []
cz = pd.read_csv(f"{OUT}/splitting_clustered_z.csv"); sb = cz[(cz.years == "2018--2023") & (cz.measure == "sib_new")].iloc[0]
nums += [macro("splitAdminBunchers", f"{sb.bunchers:.1f}"), macro("splitAdminAbove", f"{sb.just_above:.1f}"), macro("splitAdminZ", f"{sb.z_clustered:.1f}"),
         macro("splitAdminBunchersAge", f"{std['sib_new'][0]:.1f}"), macro("splitAdminAboveAge", f"{std['sib_new'][1]:.1f}")]
tr_ = pd.read_csv(f"{OUT}/rev_transition_placebo.csv").set_index("year"); nums.append(macro("transitionAboveShare", f"{tr_.loc[2023, 'bunchers_from_above']:.1f}"))
et_ = pd.read_csv(f"{OUT}/employee_transitions_conditional.csv").set_index("base_year")
nums += [macro("empToOne", f"{et_.loc[2021, 'to_1emp']:.1f}"), macro("empToOnePriorLow", f"{min(et_.loc[2019, 'to_1emp'], et_.loc[2020, 'to_1emp']):.1f}"), macro("empToOnePriorHigh", f"{max(et_.loc[2019, 'to_1emp'], et_.loc[2020, 'to_1emp']):.1f}"),
         macro("empExtraOneEmployee", f"{(et_.loc[2021, 'to_1emp'] - et_.loc[[2019, 2020], 'to_1emp'].mean()) / 100 * et_.loc[2021, 'firms_0emp_filing_next'] / 1000:.0f},000")]
fi_ = pd.read_csv(f"{OUT}/rev9_fiscal_anaf.csv").set_index("band_eur")
nums += [macro("fiscalGapBelowFiveHundred", f"{fi_.gap_share.loc[['< 60k', '60-250k', '250-500k']].sum():.0f}"), macro("fiscalGapBand", f"{fi_.gap_share.loc['500k-1M']:.0f}"),
         macro("fiscalMicroTaxBn", f"{fi_.micro_tax_paid_mlei.sum() / 1000:.1f}"), macro("fiscalSixteenBn", f"{fi_.profit_tax_if_16pct_mlei.sum() / 1000:.1f}"), macro("fiscalGapBn", f"{fi_.gap_mlei.sum() / 1000:.1f}")]
e6 = pd.read_csv(f"{OUT}/rev6_event_study_contemp.csv").set_index(["event", "year"])
nums += [macro("entryCorrected", f"{e6.loc[('2018 entry', 2018), 'corrected_pp']:.2f}"), macro("entryCorrectedSE", f"{e6.loc[('2018 entry', 2018), 'corrected_se_pp']:.2f}")]
pass

# ---- more macros: every figure quoted in the results text that a CSV in outputs/ produces ----
def r1(x): return f"{x:.1f}"
def r0(x): return f"{x:.0f}"
def rk(x): return f"{int(round(x / 1000) * 1000):,}"
dib_ = pd.read_csv(f"{OUT}/diff_in_bunching.csv").merge(pd.read_csv(f"{OUT}/diff_in_bunching_counts.csv")[["notch", "excess_share_5pct"]], on="notch"); iy = dib_.notch.str.contains("micro")
nums += [macro("dibExcessPctMin", r1(dib_[iy].excess_share_5pct.min())), macro("dibExcessPctMax", r1(dib_[iy].excess_share_5pct.max())),
         macro("dibExcessPctMinR", r0(dib_[iy].excess_share_5pct.min())), macro("dibExcessPctMaxR", r0(dib_[iy].excess_share_5pct.max())),
         macro("dibExcessTwentyThree", r1(dib_.set_index("year")[iy.values].loc[2023, "excess_share_5pct"])), macro("dibExcessTwentyFour", r1(dib_.set_index("year")[iy.values].loc[2024, "excess_share_5pct"])),
         macro("dibBTwentySeventeen", f"{dib_.set_index('year')[iy.values].loc[2017, 'b_diff']:.2f}"), macro("dibBTwentyTwentyFive", f"{dib_.set_index('year')[iy.values].loc[2025, 'b_diff']:.2f}"),
         macro("yearEndFifteenM", f"{dib_[dib_.notch.str.contains('end-2015')].missing_mass_above.iloc[0]:.2f}")]  # no bootstrap SE exists for m; boot_se belongs to b
qt_ = pd.read_csv(f"{OUT}/rev2_quantities.csv"); iq = qt_.notch.str.contains("micro")
nums += [macro("bnMin", f"{qt_[iq].B_over_N_pct.min():.2f}"), macro("bnMax", f"{qt_[iq].B_over_N_pct.max():.2f}")]
bb_ = pd.read_csv(f"{OUT}/rev3_block_bootstrap.csv"); ib = bb_.notch.str.contains("micro"); rb_ = pd.read_csv(f"{OUT}/rev2_robustness.csv"); ir = rb_.notch.str.contains("micro"); wc_ = pd.read_csv(f"{OUT}/rev8_window_counts.csv"); iw = wc_.notch.str.contains("micro")
nums += [macro("blockSEMin", f"{bb_[ib].block_boot_se.min():.2f}"), macro("blockSEMax", f"{bb_[ib].block_boot_se.max():.2f}"), macro("looMax", f"{(rb_.b_loo_max - rb_.b_loo_min)[ir].max():.2f}"),
         macro("winTenLow", r0(100 * (1 - rb_.b_win10 / rb_.b_base)[ir].min())), macro("winTenHigh", r0(100 * (1 - rb_.b_win10 / rb_.b_base)[ir].max())),
         macro("winTenExcLow", r0(100 * (1 - wc_.excess_win10 / wc_.excess_win20)[iw].min())), macro("winTenExcHigh", r0(100 * (1 - wc_.excess_win10 / wc_.excess_win20)[iw].max()))]
pl_ = pd.read_csv(f"{OUT}/rev_placebo_locations.csv"); ab = pl_.b.abs(); cp_ = pd.read_csv(f"{OUT}/rev7_count_based_placebo.csv"); cab = cp_.b_count.abs().sort_values(ascending=False)
nums += [macro("placeboN", str(len(pl_))), macro("placeboMean", f"{pl_.b.mean():.2f}"), macro("placeboSD", f"{pl_.b.std():.2f}"), macro("placeboPNinetyFive", f"{ab.quantile(.95):.2f}"), macro("placeboPNinetyNine", f"{ab.quantile(.99):.2f}"), macro("placeboMax", f"{ab.max():.2f}"),
         macro("placeboCountMax", f"{cab.iloc[0]:.2f}"), macro("placeboCountSecond", f"{cab.iloc[1]:.2f}"), macro("placeboNetPNinetyFive", r0(cp_.net_pct_of_window.abs().quantile(.95)))]
cb_ = pd.read_csv(f"{OUT}/rev7_count_based.csv"); cb_["yr"] = cb_.notch.str[:4].astype(int); cbi = cb_[cb_.notch.str.contains("micro")].set_index("yr"); d0_ = pd.read_csv(f"{OUT}/diff_in_bunching.csv").set_index("notch")
netpct = 100 * cbi.net_window / cbi.notch.map(d0_.firms_in_window); late = cbi.index.isin(range(2019, 2025))
nums += [macro("countBTwentySeventeen", f"{cbi.loc[2017, 'b_count']:.2f}"), macro("countBTwentyTwentyFive", f"{cbi.loc[2025, 'b_count']:.2f}"), macro("netPctLow", r0(netpct[late].min())), macro("netPctHigh", r0(netpct[late].max())),
         macro("deficitShareMax", r0(cbi.share_of_excess_found_above[late].max() * 100))]
sc_ = pd.read_csv(f"{OUT}/rev4_sector.csv"); s23 = sc_[sc_.year == 2023].set_index("section"); serv = ["F", "L", "M", "N", "Q"]
nums += [macro("secServicesLow", r0(s23.loc[serv].excess_share_pct.min())), macro("secServicesHigh", r0(s23.loc[serv].excess_share_pct.max())), macro("secInfo", r0(s23.loc["J", "excess_share_pct"])), macro("secTrade", r0(s23.loc["G", "excess_share_pct"])),
         macro("secTransport", r1(s23.loc["H", "excess_share_pct"])), macro("secAgri", r0(s23.loc["A", "excess_share_pct"])), macro("secHospitality", r1(s23.loc["I", "excess_share_pct"])),
         macro("secMarginLow", r0(100 * s23.loc[["J", "L", "M", "N", "Q"]].median_margin_bunchers.min())), macro("secMarginHigh", r0(100 * s23.loc[["J", "L", "M", "N", "Q"]].median_margin_bunchers.max()))]
ml_ = pd.read_csv(f"{OUT}/rev8_margins_lagged.csv"); mb = ml_[ml_.group == "bunchers"]; ma = ml_[ml_.group == "just_above"]
nums += [macro("lagMarginBunchLow", r0(100 * mb.median_margin_lag.min())), macro("lagMarginBunchHigh", r0(100 * mb.median_margin_lag.max())), macro("lagMarginAboveLow", r0(100 * ma.median_margin_lag.min())), macro("lagMarginAboveHigh", r0(100 * ma.median_margin_lag.max())),
         macro("lagShareBunchLow", r0(mb.share_lag_gt_cut.min())), macro("lagShareBunchHigh", r0(mb.share_lag_gt_cut.max())), macro("lagShareAboveLow", r0(ma.share_lag_gt_cut.min())), macro("lagShareAboveHigh", r0(ma.share_lag_gt_cut.max()))]
dm_ = pd.read_csv(f"{OUT}/rev9_dib_by_margin3.csv"); dm_["yr"] = dm_.notch.str[:4].astype(int); dm_["t"] = dm_.b / dm_.se
G_ = {g: dm_[dm_.group == g].set_index("yr") for g in ("gain", "low positive", "loss")}
nums += [macro("gainBLow", r1(G_["gain"].b.min())), macro("gainBHigh", r1(G_["gain"].b.max())), macro("gainExcLow", r0(G_["gain"].excess_pct_of_window.min())), macro("gainExcHigh", r0(G_["gain"].excess_pct_of_window.max())),
         macro("lowBLow", r0(G_["low positive"].b.min() if G_["low positive"].b.min() > 0 else 0.0)), macro("lowBHigh", r1(G_["low positive"].b.max())), macro("lowExcLow", r0(G_["low positive"].excess_pct_of_window.min() if G_["low positive"].excess_pct_of_window.min() > 0 else 0.0)), macro("lowExcHigh", r0(G_["low positive"].excess_pct_of_window.max())),
         macro("lossBLow", r1(G_["loss"].b.min())), macro("lossBHigh", r1(G_["loss"].b.max())), macro("lossExcLow", r1(G_["loss"].excess_pct_of_window.min())), macro("lossExcHigh", r0(G_["loss"].excess_pct_of_window.max())),
         macro("lossSigCount", {6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven"}[int((G_["loss"].t > 2).sum())]),
         macro("lossBelowYears", ", ".join(str(y) for y in G_["loss"].index[G_["loss"].t <= 2])), macro("lossBelowCount", {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}[int((G_["loss"].t <= 2).sum())]),
         macro("lossBelowTLow", r1(G_["loss"].t[G_["loss"].t <= 2].min())), macro("lossBelowTHigh", r1(G_["loss"].t[G_["loss"].t <= 2].max())),
         macro("gainFifteenB", r1(G_["gain"].loc[2015, "b"])), macro("gainFifteenExc", r0(G_["gain"].loc[2015, "excess_pct_of_window"])), macro("lowFifteenB", r1(G_["low positive"].loc[2015, "b"])), macro("lowFifteenExc", r0(G_["low positive"].loc[2015, "excess_pct_of_window"])),
         macro("gainTwentyFourB", r1(G_["gain"].loc[2024, "b"])), macro("gainTwentyFiveB", r1(G_["gain"].loc[2025, "b"])), macro("lowTwentyFourB", r1(G_["low positive"].loc[2024, "b"])), macro("lowTwentyFiveB", r1(G_["low positive"].loc[2025, "b"]))]
e6_ = pd.read_csv(f"{OUT}/rev6_event_study_contemp.csv").set_index(["event", "year"]); e9_ = pd.read_csv(f"{OUT}/rev9_event_study_means.csv").set_index(["event", "year"]); fs_ = pd.read_csv(f"{OUT}/rev7_did_firststage.csv")
B11_ = pd.read_csv(f"{OUT}/rev11_firststage_legal_attrition.csv"); b11 = {d: B11_[B11_.design == d].set_index("year") for d in B11_.design.unique()}
en, ex = e6_.loc["2018 entry"], e6_.loc["2023 exit"]; enm, exm = e9_.loc["2018 entry"], e9_.loc["2023 exit"]; exw = fs_[(fs_.design == "2023 exit") & (fs_.control == "control (1.2,1.5]")].set_index("year").DiD_pp
nums += [macro("entryRawOne", r1(en.loc[2018, "raw_DiD_pp"])), macro("entryRawOneSE", r1(en.loc[2018, "raw_se_pp"])), macro("entryBaseMedian", r1(b11["2018 entry"].loc[2017, "median_margin_bal_T"])),
         macro("entryCorrOne", r1(en.loc[2018, "corrected_pp"])), macro("entryCorrOneSE", r1(en.loc[2018, "corrected_se_pp"])), macro("entryCorrTwo", r1(en.loc[2019, "corrected_pp"])), macro("entryCorrTwoSE", r1(en.loc[2019, "corrected_se_pp"])), macro("entryCorrThree", r1(en.loc[2020, "corrected_pp"])), macro("entryCorrThreeSE", r1(en.loc[2020, "corrected_se_pp"])),
         macro("exitRawOne", r1(-ex.loc[2023, "raw_DiD_pp"])), macro("exitRawTwo", r1(-ex.loc[2024, "raw_DiD_pp"])), macro("exitRawThree", r1(-ex.loc[2025, "raw_DiD_pp"])), macro("exitBaseMedian", r1(b11["2023 exit"].loc[2022, "median_margin_bal_T"])),
         macro("exitCorrOne", r1(ex.loc[2023, "corrected_pp"])), macro("exitCorrOneSE", r1(ex.loc[2023, "corrected_se_pp"])), macro("exitCorrTwo", r1(ex.loc[2024, "corrected_pp"])), macro("exitCorrTwoSE", r1(ex.loc[2024, "corrected_se_pp"])), macro("exitCorrThree", r1(ex.loc[2025, "corrected_pp"])), macro("exitCorrThreeSE", r1(ex.loc[2025, "corrected_se_pp"])),
         macro("exitWideLow", r1(-exw.loc[[2023, 2024, 2025]].max())), macro("exitWideHigh", r1(-exw.loc[[2023, 2024, 2025]].min())),
         macro("entryMeanOne", r1(enm.loc[2018, "raw_mean_DiD_pp"])), macro("entryMeanOneSE", r1(enm.loc[2018, "raw_se_pp"])), macro("entryBaseMean", r1(enm.loc[2018, "base_mean_T"])),
         macro("exitMeanOne", r1(-exm.loc[2023, "raw_mean_DiD_pp"])), macro("exitMeanTwo", r1(-exm.loc[2024, "raw_mean_DiD_pp"])), macro("exitMeanThree", r1(-exm.loc[2025, "raw_mean_DiD_pp"])), macro("exitMeanSELow", r1(exm.loc[[2023, 2024, 2025], "raw_se_pp"].min())), macro("exitMeanSEHigh", r1(exm.loc[[2023, 2024, 2025], "raw_se_pp"].max())),
         macro("exitBaseMean", r1(exm.loc[2023, "base_mean_T"])), macro("exitMeanRelLow", r0(100 * -exm.loc[2023, "raw_mean_DiD_pp"] / exm.loc[2023, "base_mean_T"])), macro("exitMeanRelHigh", r0(100 * -exm.loc[2025, "raw_mean_DiD_pp"] / exm.loc[2025, "base_mean_T"])),
         macro("exitRelLow", r0(100 * -ex.loc[2023, "raw_DiD_pp"] / b11["2023 exit"].loc[2022, "median_margin_bal_T"])), macro("exitRelHigh", r0(100 * -ex.loc[2025, "raw_DiD_pp"] / b11["2023 exit"].loc[2022, "median_margin_bal_T"]))]
en_, enw, ex_, exw_ = b11["2018 entry"], b11["2018 entry, wide control"], b11["2023 exit"], b11["2023 exit, wide control"]; H = [2018, 2019, 2020]; HX = [2023, 2024, 2025]
nums += [macro("psEntryMedLow", r1(en_.loc[H].per_switch_legal_median.min())), macro("psEntryMedHigh", r1(en_.loc[H].per_switch_legal_median.max())), macro("psEntryMeanLow", r1(en_.loc[H].per_switch_legal_mean.min())), macro("psEntryMeanHigh", r1(en_.loc[H].per_switch_legal_mean.max())),
         macro("psEntryWideMedLow", r1(enw.loc[H].per_switch_legal_median.min())), macro("psEntryWideMedHigh", r1(enw.loc[H].per_switch_legal_median.max())), macro("psEntryWideMeanLow", r1(enw.loc[H].per_switch_legal_mean.min())), macro("psEntryWideMeanHigh", r1(enw.loc[H].per_switch_legal_mean.max())),
         macro("psExitWideMedLow", r1(exw_.loc[HX].per_switch_legal_median.min())), macro("psExitWideMedHigh", r1(exw_.loc[HX].per_switch_legal_median.max())), macro("psExitWideMeanLow", r1(exw_.loc[HX].per_switch_legal_mean.min())), macro("psExitWideMeanHigh", r1(exw_.loc[HX].per_switch_legal_mean.max())),
         macro("eligEntryTBase", r0(en_.loc[2017, "eligible_T"])), macro("eligEntryTOne", r0(en_.loc[2018, "eligible_T"])), macro("eligEntryCBase", r0(en_.loc[2017, "eligible_C"])), macro("eligEntryCOne", r0(en_.loc[2018, "eligible_C"])), macro("eligEntryWideCOne", r0(enw.loc[2018, "eligible_C"])),
         macro("fsEntryLegal", r0(en_.loc[2018, "fs_legal_pp"])), macro("fsEntryLegalWide", r0(enw.loc[2018, "fs_legal_pp"])), macro("fsEntryInferred", r0(en_.loc[2018, "fs_inferred_pp"])), macro("fsEntryInferredWide", r0(enw.loc[2018, "fs_inferred_pp"])),
         macro("fpLow", r0(en_.inferred_micro_among_ineligible_T.min())), macro("fpHigh", r0(en_.inferred_micro_among_ineligible_T.max())),
         macro("eligExitTBase", r0(ex_.loc[2022, "eligible_T"])), macro("eligExitCBase", r0(ex_.loc[2022, "eligible_C"])), macro("eligExitWideCBase", r0(exw_.loc[2022, "eligible_C"])), macro("eligExitTOne", r0(ex_.loc[2023, "eligible_T"])), macro("eligExitCOne", r0(ex_.loc[2023, "eligible_C"])),
         macro("attrGapMax", r1(pd.concat([(en_.survival_T - en_.survival_C).abs(), (ex_.survival_T - ex_.survival_C).abs()]).max())),
         macro("unbalExitOne", r1(-ex_.loc[2023, "did_median_unbal"])), macro("unbalExitTwo", r1(-ex_.loc[2024, "did_median_unbal"])), macro("unbalExitThree", r1(-ex_.loc[2025, "did_median_unbal"])),
         macro("leeExitMax", r1(pd.concat([(ex_.loc[HX].lee_lower - ex_.loc[HX].did_mean_unbal).abs(), (ex_.loc[HX].lee_upper - ex_.loc[HX].did_mean_unbal).abs()]).max())),
         macro("unbalExitMeanLow", r1(-ex_.loc[HX].did_mean_unbal.max())), macro("unbalExitMeanHigh", r1(-ex_.loc[HX].did_mean_unbal.min())),
         macro("psEntryMedOne", r1(en_.loc[2018, "per_switch_legal_median"])), macro("psEntryRelOne", r0(100 * en_.loc[2018, "per_switch_legal_median"] / en_.loc[2017, "median_margin_bal_T"])),
         macro("psExitMedLow", r1(ex_.loc[HX].per_switch_legal_median.min())), macro("psExitMedHigh", r1(ex_.loc[HX].per_switch_legal_median.max())), macro("psExitMeanLow", r1(ex_.loc[HX].per_switch_legal_mean.min())), macro("psExitMeanHigh", r1(ex_.loc[HX].per_switch_legal_mean.max())),
         macro("leeEntryLateMax", r1(pd.concat([(en_.loc[[2019, 2020]].lee_lower - en_.loc[[2019, 2020]].did_mean_unbal).abs(), (en_.loc[[2019, 2020]].lee_upper - en_.loc[[2019, 2020]].did_mean_unbal).abs()]).max())),
         macro("attritionMax", r0(100 - min(en_.survival_T.min(), en_.survival_C.min()))),
         macro("psEntryMeanOne", r1(en_.loc[2018, "per_switch_legal_mean"])), macro("psEntryMeanRelOne", r0(100 * en_.loc[2018, "per_switch_legal_mean"] / en_.loc[2017, "mean_margin_bal_T"])),
         macro("psEntryMeanRebasedOne", r1(en_.loc[2018, "per_switch_rebased_mean"])), macro("psEntryMeanRebasedRelOne", r0(100 * en_.loc[2018, "per_switch_rebased_mean"] / en_.loc[2017, "mean_margin_bal_T"])),
         macro("psEntryMeanRebasedTwo", r1(en_.loc[2019, "per_switch_rebased_mean"])), macro("psEntryMeanRebasedThree", r1(en_.loc[2020, "per_switch_rebased_mean"])),
         macro("psEntryMeanLinTrendOne", r1(en_.loc[2018, "per_switch_lintrend_mean"])), macro("psEntryMeanLinTrendRelOne", r0(100 * en_.loc[2018, "per_switch_lintrend_mean"] / en_.loc[2017, "mean_margin_bal_T"])),
         macro("psEntryMeanLinTrendThree", r1(en_.loc[2020, "per_switch_lintrend_mean"])), macro("psEntryMeanLinTrendRelThree", r0(100 * en_.loc[2020, "per_switch_lintrend_mean"] / en_.loc[2017, "mean_margin_bal_T"])),
         macro("psEntryWideMeanOne", r1(enw.loc[2018, "per_switch_legal_mean"])), macro("psEntryWideMeanRelOne", r0(100 * enw.loc[2018, "per_switch_legal_mean"] / enw.loc[2017, "mean_margin_bal_T"])),
         macro("entryPreMeanTwo", f"{en_.loc[2015, 'did_mean_bal']:+.1f}"), macro("entryPreMeanOne", f"{en_.loc[2016, 'did_mean_bal']:+.1f}"),
         macro("psExitWideRebasedLow", r1(exw_.loc[HX].per_switch_rebased_mean.min())), macro("psExitWideRebasedHigh", r1(exw_.loc[HX].per_switch_rebased_mean.max())),
         macro("psExitWideRebasedRelLow", r0(100 * exw_.loc[HX].per_switch_rebased_mean.min() / exw_.loc[2022, "mean_margin_bal_T"])), macro("psExitWideRebasedRelHigh", r0(100 * exw_.loc[HX].per_switch_rebased_mean.max() / exw_.loc[2022, "mean_margin_bal_T"])),
         macro("psExitWideLinTrendLow", r1(exw_.loc[HX].per_switch_lintrend_mean.min())), macro("psExitWideLinTrendHigh", r1(exw_.loc[HX].per_switch_lintrend_mean.max())),
         macro("psExitWideLinTrendRelLow", r0(100 * exw_.loc[HX].per_switch_lintrend_mean.min() / exw_.loc[2022, "mean_margin_bal_T"])), macro("psExitWideLinTrendRelHigh", r0(100 * exw_.loc[HX].per_switch_lintrend_mean.max() / exw_.loc[2022, "mean_margin_bal_T"])),
         macro("psExitWideMeanRelLow", r0(100 * exw_.loc[HX].per_switch_legal_mean.min() / exw_.loc[2022, "mean_margin_bal_T"])), macro("psExitWideMeanRelHigh", r0(100 * exw_.loc[HX].per_switch_legal_mean.max() / exw_.loc[2022, "mean_margin_bal_T"])),
         macro("psExitMeanRelLow", r0(100 * ex_.loc[HX].per_switch_legal_mean.min() / ex_.loc[2022, "mean_margin_bal_T"])), macro("psExitMeanRelHigh", r0(100 * ex_.loc[HX].per_switch_legal_mean.max() / ex_.loc[2022, "mean_margin_bal_T"])),
         macro("exitWidePreMedTwo", f"{exw_.loc[2020, 'did_median_bal']:+.1f}"), macro("exitWidePreMedOne", f"{exw_.loc[2021, 'did_median_bal']:+.1f}"), macro("exitWidePreMean", f"{exw_.loc[2022, 'pre_mean_did_mean']:+.1f}"),
         macro("exitWideEligTwentyOne", r0(exw_.loc[2021, "eligible_C"])), macro("exitNarrowPreMedMax", r1(ex_.loc[[2020, 2021]].did_median_bal.abs().max()))]
fa_ = pd.read_csv(f"{OUT}/rev8_firststage_anaf.csv"); fn = fa_[fa_.control == "control (1.0,1.2]"].set_index(["group", "snapshot"]).anaf_micro_pct
nums += [macro("anafTOne", r0(fn.loc[("treated", "Aug 2023")])), macro("anafTTwo", r0(fn.loc[("treated", "Jun 2024")])), macro("anafCOne", r0(fn.loc[("control", "Aug 2023")])), macro("anafCTwo", r0(fn.loc[("control", "Jun 2024")]))]
SO_ = pd.read_csv(f"{OUT}/rev11_surplus_origin.csv").set_index("year"); mil = SO_.loc[[2018, 2019, 2021, 2022]]
rh = lambda x: f"{int(round(x / 100) * 100):,}"
nums += [macro("surplusBelowLow", rh(mil.surplus_from_below.min())), macro("surplusBelowHigh", rh(mil.surplus_from_below.max())), macro("surplusAboveTwentyThree", rh(SO_.loc[2023, "surplus_from_above"])),
         macro("newFirmShareMax", r0(100 * (SO_.surplus_new_firm / SO_.surplus_total).max()))]
SP_ = pd.read_csv(f"{OUT}/rev11_surplus_origin_placebo.csv"); spm = SP_.groupby("year")[["surplus_total_pct", "surplus_from_below_pct"]].mean()
net_fb = (SO_.loc[[2018, 2019, 2020, 2021, 2022], "surplus_from_below_pct"] - spm.loc[[2018, 2019, 2020, 2021, 2022], "surplus_from_below_pct"])
nums += [macro("placeboSurplusTotalMaxAbs", r0(SP_.surplus_total_pct.abs().max())), macro("fromBelowPlaceboTwentyOne", r0(spm.loc[2021, "surplus_from_below_pct"])), macro("fromBelowPlaceboTwentyTwo", r0(spm.loc[2022, "surplus_from_below_pct"])),
         macro("fromBelowPlaceboTwenty", r0(-spm.loc[2020, "surplus_from_below_pct"])), macro("surplusBelowNetLow", r0(net_fb.min())), macro("surplusBelowNetHigh", r0(net_fb.max()))]
H15_ = pd.read_csv(f"{OUT}/rev11_yearend2015_headcount.csv").set_index(["year", "band"]); es_ = pd.read_csv(f"{OUT}/rev9_escape_2015.csv").set_index(["cohort", "band"]); ym = pd.read_csv(f"{OUT}/rev8_2015_yearend_margins.csv").set_index(["year", "band"])
nums += [macro("spikeOwnBE", r0(H15_.loc[(2015, "0-3% above"), "below_own_breakeven_pct"])), macro("belowOwnBE", r0(H15_.loc[(2015, "5-0% below"), "below_own_breakeven_pct"])), macro("aboveOwnBE", r0(H15_.loc[(2015, "3-10% above"), "below_own_breakeven_pct"])),
         macro("spikeTurnBelow", r0(H15_.loc[(2015, "0-3% above"), "turnover_below_location_pct"])), macro("spikeTurnBelowFourteen", r0(H15_.loc[(2014, "0-3% above"), "turnover_below_location_pct"])),
         macro("spikeMedianMargin", r1(100 * ym.loc[(2015, "0-3% above"), "median_margin"])), macro("escapeGrowthSpike", r1(es_.loc[("2015->2016", "0-3% above"), "next_rev_growth_pct"])), macro("escapeGrowthAbove", r1(es_.loc[("2015->2016", "3-10% above"), "next_rev_growth_pct"])),
         macro("escapeBelowShare", r0(es_.loc[("2015->2016", "0-3% above"), "next_below_location_pct"]))]
lf_ = pd.read_csv(f"{OUT}/rev2_lei_modal_fine.csv").set_index("year"); cur_prev = (lf_.thr_cur - lf_.thr_prev).loc[[2019, 2020, 2021]]
nums += [macro("leiModalLow", f"{int(lf_.dist_5k_to_prev.abs().min()):,}"), macro("leiModalHigh", f"{int(lf_.dist_5k_to_prev.abs().max()):,}"), macro("leiCurPrevLow", rk(cur_prev.min())), macro("leiCurPrevHigh", rk(cur_prev.max())),
         macro("leiCeilLow", f"{lf_.thr_prev.loc[2018] / 1e6:.2f}"), macro("leiCeilHigh", f"{lf_.thr_prev.loc[2022] / 1e6:.2f}")]
gs_ = pd.read_csv(f"{OUT}/rev8_growth_below_summary.csv"); gs_.columns = ["year", "type"] + list(gs_.columns[2:]); gp = gs_.pivot(index="year", columns="type", values="diff_5_20_minus_20_35"); gap = (gp["notch"] - gp["controls (mean)"]).abs()
nums += [macro("growthGapLow", r1(gap.min())), macro("growthGapHigh", r1(gap.max()))]
sw_ = pd.read_csv(f"{OUT}/rev10_exclusion_sweep.csv"); b25_ = sw_[sw_.cutoff_pct == 25].set_index("notch").b
def swmax(c, yr): d = (sw_[sw_.cutoff_pct == c].set_index("notch").b - b25_).dropna(); return d[[n for n in d.index if n[:4] >= str(yr) and "micro" in n]].abs().max()
nums += [macro("sweepThirtyFive", f"{swmax(35, 2016):.2f}"), macro("sweepFifty", f"{swmax(50, 2017):.2f}"), macro("sweepSeventyFive", f"{swmax(75, 2017):.2f}")]
nums += [macro("fiscalMicroRateLow", r1(fi_.micro_tax_over_rev_pct.loc[["< 60k", "60-250k", "250-500k"]].min())), macro("fiscalMicroRateHigh", r1(fi_.micro_tax_over_rev_pct.loc[["< 60k", "60-250k", "250-500k"]].max())),
         macro("fiscalInferredBn", f"{fi_.inferred_micro_tax_mlei.sum() / 1000:.1f}"), macro("fiscalInferredAboveOneM", rk(fi_.loc["> 1M", "inferred_micro_firms"])), macro("fiscalProfitAboveOneM", rk(fi_.loc["> 1M", "profit_firms"])), macro("fiscalFirmsAboveOneM", rk(fi_.loc["> 1M", "firms"]))]
em_ = pd.read_csv(f"{OUT}/employee_margin.csv", index_col=0)
nums += [macro("empOneTwentyOne", r1(em_.loc[2021, "1"])), macro("empOneTwentyTwo", r1(em_.loc[2022, "1"])), macro("empOneTwentyThree", r1(em_.loc[2023, "1"]))]
nums += [macro("splitUnderThreeBunchers", r0(100 * ag.loc["0-2", "n_bunchers"] / ag.n_bunchers.sum())), macro("splitUnderThreeAbove", r0(100 * ag.loc["0-2", "n_just_above"] / ag.n_just_above.sum()))]
open(f"{T}/numbers.tex", "w").write("% generated by make_tables.py; do not edit\n" + "\n".join(nums) + "\n"); print("numbers.tex written:", len(nums), "macros")

# ---- twelfth round (exploratory, version 2): compliance cost vs option value for loss-making bunchers. Tables are written but not \input anywhere. ----
def rev12_tables():
    need = ["rev12_test1_transitions", "rev12_test1_pooled_diff", "rev12_test2_optout", "rev12_test2_optout_2yr", "rev12_test2_tax_paid", "rev12_test2_stayers_leavers", "rev12_test3_subgroups", "rev12_test3_pooled", "rev12_test1_by_subgroup"]
    if not all(os.path.exists(f"{OUT}/{n}.csv") for n in need): print("rev12 outputs missing; skipping rev12 tables"); return
    pc = lambda x, d=1: f"{100 * x:.{d}f}"; flag = lambda n: f"{n:,}" + ("$^{\\dagger}$" if n < 100 else "")
    GL = {"treated": "bunchers (0--5\\% below)", "comp_a_10_25_below": "loss firms 10--25\\% below", "comp_b_control_years": "same band, control years"}
    # Test 1
    t1 = pd.read_csv(f"{OUT}/rev12_test1_transitions.csv"); rows = []
    for n_ in t1.notch.unique():
        g = t1[t1.notch == n_]
        for _, r in g.iterrows():
            rows.append((lab(n_) if r.group == "treated" else "", GL[r.group], flag(int(r.n)), f"{pc(r.filed_1)}", f"{pc(r.pos_1)} ({pc(r.pos_1_se)})", f"{pc(r.medmargin_1)}", f"{pc(r.filed_2)}", f"{pc(r.pos_2)} ({pc(r.pos_2_se)})", f"{pc(r.medmargin_2)}"))
    w("rev12_test1", tab(["Notch", "Group", "$n$", "Filed $t+1$ (\\%)", "Profit $>0$ in $t+1$ (\\%)", "Median margin $t+1$ (\\%)", "Filed $t+2$ (\\%)", "Profit $>0$ in $t+2$ (\\%)", "Median margin $t+2$ (\\%)"], rows, "llrrrrrrr",
        "Test 1: do loss-making bunchers become profitable? Outcomes at $t+1$ and $t+2$ (exploratory, not in the paper)", "tab:rev12test1",
        "Loss-making firms: pre-tax margin $\\le 0$ in $t-1$. Bunchers: revenue 0--5\\% below the in-year notch in $t$. Comparison (a): loss-making firms 10--25\\% below the notch in $t$. Comparison (b): loss-making firms in the same quantile band of the loss-group distribution in the admissible control years (2015--2023), outcomes measured relative to the control year. Profit $>0$ and median margin among firms with a positive-revenue statement in that year. Bootstrap standard errors over firms, 500 draws, in parentheses. $^{\\dagger}$ fewer than 100 firms.", r"\scriptsize", landscape=True))
    d = pd.read_csv(f"{OUT}/rev12_test1_pooled_diff.csv"); SL = {"filed": "filed (\\%)", "pos": "profit $>0$ (\\%)", "medmargin": "median margin (\\%)"}
    rows = [(GL[r.comparison], f"$t+{int(r.horizon)}$", SL[r.stat], pc(r.treated), pc(r.comparison_value), f"{100 * r['diff']:+.1f} ({pc(r.se)})", f"{r.t:.1f}") for _, r in d.iterrows()]
    w("rev12_test1_diff", tab(["Comparison", "Horizon", "Outcome", "Bunchers", "Comparison", "Difference (SE)", "$t$"], rows, "lllrrrr",
        "Test 1 pooled over the 2016--2023 notches: bunchers minus comparison group", "tab:rev12test1diff", "Pooled firm-years; 3,027 bunchers, 10,038 in comparison (a), 17,542 in comparison (b). Standard errors combine the two groups' bootstrap standard errors.", r"\footnotesize"))
    # Test 2
    t2 = pd.read_csv(f"{OUT}/rev12_test2_optout.csv"); order = ["persistent loss (2022-2024)", "one-year loss (2023 only)", "other loss pattern", "loss in 2023, no 2024 statement", "low positive (0-6.25%)", "high (>6.25%)", "all"]
    S = {s_: t2[t2["sample"] == s_].set_index("group") for s_ in t2["sample"].unique()}; b0 = S["baseline"]; rows = []
    for g in order:
        r = b0.loc[g]; rows.append((g.replace("%", "\\%"), flag(int(r.n)), f"{r['micro_Aug 2023_pct']:.1f} ({r['micro_Aug 2023_se']:.2f})", f"{r['micro_Jun 2024_pct']:.1f} ({r['micro_Jun 2024_se']:.2f})", f"{r['profit_Jun 2024_pct']:.1f}",
                                   f"{S['drop consulting-type CAEN'].loc[g, 'micro_Aug 2023_pct']:.1f} / {S['drop consulting-type CAEN'].loc[g, 'micro_Jun 2024_pct']:.1f}", f"{S['single administrator/representative'].loc[g, 'micro_Aug 2023_pct']:.1f} / {S['single administrator/representative'].loc[g, 'micro_Jun 2024_pct']:.1f}"))
    t2b = pd.read_csv(f"{OUT}/rev12_test2_optout_2yr.csv").set_index("group")
    for g in ["loss in 2022 and 2023", "profit 2022, loss 2023", "loss 2022, profit 2023", "margin above 6.25% in 2022 and 2023"]:
        r = t2b.loc[g]; rows.append(("\\quad " + g.replace("%", "\\%") + " (no 2024 condition)", flag(int(r.n)), f"{r['micro_Aug 2023_pct']:.1f} ({r['micro_Aug 2023_se']:.2f})", f"{r['micro_Jun 2024_pct']:.1f} ({r['micro_Jun 2024_se']:.2f})", f"{r['profit_Jun 2024_pct']:.1f}", "--", "--"))
    w("rev12_test2_optout", tab(["Margin pattern", "$n$", "Micro, Aug 2023 (\\%)", "Micro, Jun 2024 (\\%)", "Profit tax, Jun 2024 (\\%)", "Micro, no consulting CAEN (Aug 23 / Jun 24)", "Micro, single administrator (Aug 23 / Jun 24)"], rows, "lrrrrrr",
        "Test 2: registration for the micro-enterprise tax after the 2023 opt-out, by margin pattern (exploratory, not in the paper)", "tab:rev12test2",
        "Firms inferred to be micro-enterprises in 2022, with revenue below \\euro{}500,000 in 2022 (end-2022 rate) and 2023 (in-year test), at least one employee at end-2022, outside CAEN 55--56. Groups: persistent loss = margin $\\le 0$ in 2022, 2023 and 2024; one-year loss = $\\le 0$ in 2023 only; low positive and high by the 2023 margin. Micro = IMP120 in the ANAF registry snapshot; profit tax = IMP100. Bootstrap standard errors over firms (500 draws) in parentheses. Consulting-type CAEN: 7010, 7021, 7022, 6202, 7490, 7111, 7112.", r"\scriptsize", landscape=True))
    tt = pd.read_csv(f"{OUT}/rev12_test2_tax_paid.csv")
    rows = [(r.stayers_defined_by, flag(int(r.n)), f"{int(r.tax_2023_median_lei):,}", f"{int(r.tax_2023_mean_lei):,}", f"{int(r.tax_2023_p25_lei):,} / {int(r.tax_2023_p75_lei):,}", f"{r.tax_2023_total_mlei:.1f}", f"{r.rate_median_pct:.2f}", f"{r.rate_p25_pct:.2f} / {r.rate_p75_pct:.2f}", f"{int(r.median_revenue_2023_lei):,}", f"{r.median_loss_2023_pct_of_revenue:.1f}") for _, r in tt.iterrows()]
    w("rev12_test2_tax", tab(["Stayers at", "$n$", "Tax 2023, median (lei)", "mean", "p25 / p75", "total (m lei)", "Rate, median (\\% rev.)", "p25 / p75", "Median revenue 2023 (lei)", "Median loss 2023 (\\% rev.)"], rows, "lrrrrrrrrr",
        "Test 2: micro-enterprise tax accrued in 2023 by persistent-loss firms that stayed in the regime", "tab:rev12test2tax", "Tax = gross minus net result in the 2023 accounts. A lower bound on what avoiding the profit-tax system was worth to these firms; staying also forfeits the carry-forward of the loss.", r"\footnotesize"))
    ss = pd.read_csv(f"{OUT}/rev12_test2_stayers_leavers.csv"); ss = ss[ss.n > 0]
    rows = [(r.snapshot, r.status, flag(int(r.n)), f"{r.median_employees_2022:.0f}", f"{r.share_employees_ge2_pct:.1f}", f"{r.median_assets_2022_klei:,.0f}", f"{r.median_revenue_2022_klei:,.0f}", f"{r.median_age_2023:.0f}", f"{r.share_age_le3_pct:.1f}", f"{r.median_margin_2022_pct:.1f}", f"{r.median_margin_2023_pct:.1f}", f"{r.consulting_caen_pct:.1f}") for _, r in ss.iterrows()]
    w("rev12_test2_stayers", tab(["Snapshot", "Status", "$n$", "Median employees 2022", "2+ employees (\\%)", "Median assets 2022 (k lei)", "Median revenue 2022 (k lei)", "Median age 2023", "Age $\\le 3$ (\\%)", "Median margin 2022 (\\%)", "2023 (\\%)", "Consulting CAEN (\\%)"], rows, "llrrrrrrrrrr",
        "Test 2: persistent-loss firms that stayed in the regime versus those that left", "tab:rev12test2stayers", "Stayed: IMP120 flag in the snapshot; left: in the registry without the flag. Total assets = fixed plus current assets plus prepaid expenses.", r"\scriptsize", landscape=True))
    # Test 3
    t3 = pd.read_csv(f"{OUT}/rev12_test3_subgroups.csv"); t3p = pd.read_csv(f"{OUT}/rev12_test3_pooled.csv"); subs = list(t3.subgroup.unique()); rows = []
    for n_ in t3.notch.unique():
        g = t3[t3.notch == n_].set_index("subgroup"); rows.append((lab(n_), *[f"{g.loc[s_, 'b']:.2f} ({g.loc[s_, 'se']:.2f})" for s_ in subs], *[f"{g.loc[s_, 'excess_pct_of_window']:.1f}" for s_ in subs]))
    g = t3p.set_index("subgroup"); rows.append(("pooled (window-weighted)", *[f"{g.loc[s_, 'b_weighted']:.2f} ({g.loc[s_, 'b_weighted_se']:.2f})" for s_ in subs], *[f"{g.loc[s_, 'excess_pct_of_window']:.1f}" for s_ in subs]))
    SN = {"all loss firms": "all", "headcount t-1: 0-1": "0--1 empl.", "headcount t-1: 2+": "2+ empl.", "assets t-1: below window median": "assets $<$ med.", "assets t-1: above window median": "assets $\\ge$ med."}
    w("rev12_test3", tab(["Notch", *[f"$b$ (SE): {SN[s_]}" for s_ in subs], *[f"excess \\%: {SN[s_]}" for s_ in subs]], rows, "l" + "r" * (2 * len(subs)),
        "Test 3: loss-group difference-in-bunching within subgroups by headcount and total assets in $t-1$ (exploratory, not in the paper)", "tab:rev12test3",
        "Firms with a pre-tax margin $\\le 0$ in $t-1$, split by headcount in $t-1$ and by total assets in $t-1$ relative to the median of loss-making firms in that year's $\\pm$20\\% window (own window in each control year). Each subgroup is matched at its own quantile in the same control years as Table 3 of the paper. Multinomial bootstrap standard errors, 2,000 draws. The smallest window holds 284 firms.", r"\scriptsize", landscape=True))
    t13 = pd.read_csv(f"{OUT}/rev12_test1_by_subgroup.csv"); rows = []
    for s_ in t13.subgroup.unique():
        g = t13[t13.subgroup == s_]
        for _, r in g.iterrows(): rows.append((SN[s_] if r.group == "treated" else "", GL[r.group], flag(int(r.n)), f"{pc(r.pos_1)} ({pc(r.pos_1_se)})", pc(r.medmargin_1), f"{pc(r.pos_2)} ({pc(r.pos_2_se)})", pc(r.medmargin_2)))
    w("rev12_test1_subgroups", tab(["Subgroup", "Group", "$n$", "Profit $>0$ in $t+1$ (\\%)", "Median margin $t+1$ (\\%)", "Profit $>0$ in $t+2$ (\\%)", "Median margin $t+2$ (\\%)"], rows, "llrrrrr",
        "Test 1 within the Test 3 subgroups, pooled over the 2016--2023 notches", "tab:rev12test1sub", "Definitions as in the Test 1 and Test 3 tables. Bootstrap standard errors over firms, 500 draws.", r"\footnotesize"))
    # Checks 4-6: survival of leavers, differential exit across samples, zero vs one employee
    if all(os.path.exists(f"{OUT}/{n}.csv") for n in ("rev12_test2_survival", "rev12_test2_differential", "rev12_test3_zero_vs_one", "rev12_test2_employee_status")):
        sv = pd.read_csv(f"{OUT}/rev12_test2_survival.csv"); es = pd.read_csv(f"{OUT}/rev12_test2_employee_status.csv").set_index(["group", "snapshot", "status"])
        rows = []
        for _, r in sv.iterrows():
            key = (r.group, r.snapshot, r.status); z = es.loc[key] if key in es.index else None
            zf = lambda col: f"{z[col]:.1f}" if z is not None else "--"
            rows.append((r.group.replace("%", "\\%") if r.status.startswith("stayed") and r.snapshot == "Aug 2023" else "", r.snapshot if r.status.startswith("stayed") else "", "stayed" if r.status.startswith("stayed") else "left", flag(int(r.n)), f"{r.posrev_2025_pct:.1f}", f"{r.dead_by_sep2026_pct:.1f}", f"{r.median_rev2024_over_rev2022:.2f}", zf("zero_employees_2023_pct"), zf("zero_employees_2024_pct")))
        w("rev12_test2_survival", tab(["Group", "Snapshot", "Status", "$n$", "Positive revenue 2025 (\\%)", "Struck off, dissolved or insolvent by Sep 2026 (\\%)", "Median revenue 2024 / 2022", "No employee in 2023 (\\%)", "No employee in 2024 (\\%)"], rows, "lllrrrrrr",
            "Test 2 check: survival and employee status of stayers and leavers", "tab:rev12test2surv", "Stayed: IMP120 flag in the snapshot; left: in the registry without it. Trade-register status as of 2 September 2026: codes 1084, 1049, 1052, 1070, 1139. No employee in 2024 counts firms without a 2024 statement as missing, not zero.", r"\scriptsize", landscape=True))
        dd = pd.read_csv(f"{OUT}/rev12_test2_differential.csv")
        SAMP = {"kept employee, no consulting": "voluntary exit: kept an employee 2023--2024, no consulting CAEN", "kept employee, no consulting, groups 2022-2023 only": "voluntary exit, loss defined on 2022--2023 only",
                "active 2024-2025": "active in 2024--2025, including firms the employee rule removed", "active 2024-2025, groups 2022-2023 only": "active in 2024--2025, loss on 2022--2023 only, incl. removed firms",
                "all firms": "all firms, including firms the employee rule removed", "all firms, groups 2022-2023 only": "all firms, loss on 2022--2023 only, incl. removed firms"}
        dd["ord"] = dd["sample"].map({k: j for j, k in enumerate(SAMP)}); dd = dd.sort_values(["ord", "snapshot"]); dd["sample"] = dd["sample"].map(SAMP)
        rows = [(r["sample"], r.snapshot, flag(int(r.n_loss)), f"{r.micro_loss_pct:.1f}", flag(int(r.n_profitable)), f"{r.micro_profitable_pct:.1f}", f"{r.differential_exit_pp:.1f} ({r.se:.2f})") for _, r in dd.iterrows()]
        w("rev12_test2_differential", tab(["Sample", "Snapshot", "$n$ loss", "Micro, loss group (\\%)", "$n$ profitable", "Micro, profitable group (\\%)", "Differential exit, pp (SE)"], rows, "llrrrrr",
            "Exit from the regime after the 2023 opt-out: loss-making against profitable micro-enterprises", "tab:optoutdiff",
            "Firms inferred from their 2022 accounts to be micro-enterprises, with revenue below \\euro{}500,000 in 2022 (end-2022 rate) and 2023 (in-year test), at least one employee at end-2022, outside CAEN 55--56; 300,075 firms, all but six found in the ANAF registry. Micro = registered for the micro-enterprise tax (IMP120) in the ANAF snapshot of 31 August 2023 or June 2024. Loss group: margin $\\le 0$ in 2022, 2023 and 2024, or, in the rows marked 2022--2023 only, in both 2022 and 2023 with no condition on 2024, since a firm that moved to profit tax has a reason to report a 2024 loss. Profitable group: margin above 6.25\\% in 2023, or in both 2022 and 2023. Differential exit = profitable group's micro share minus the loss group's; bootstrap standard errors over firms, 500 draws. Voluntary exit: at least one employee in 2023 and 2024 and no consulting-type CAEN code (7010, 7021, 7022, 6202, 7490, 7111, 7112), so that neither the employee rule nor the consulting cap could have forced the exit; this is the estimate the text uses. The other rows include firms the employee rule removed, which were disproportionately loss-making, and overstate tax-motivated exit. Active: positive revenue in 2024 and 2025.", r"\footnotesize"))
        z1 = pd.read_csv(f"{OUT}/rev12_test3_zero_vs_one.csv"); subs = ["headcount t-1: 0", "headcount t-1: 1", "headcount t-1: 2+"]; rows = []
        for n_ in z1.notch.unique():
            g = z1[z1.notch == n_].set_index("subgroup"); rows.append((lab(n_) if n_ != "pooled 2018-2022" else "pooled 2018--2022 (window-weighted)", *[f"{g.loc[s_, 'b']:.2f} ({g.loc[s_, 'se']:.2f})" for s_ in subs], *[f"{g.loc[s_, 'excess_pct_of_window']:.1f}" for s_ in subs], *[f"{int(g.loc[s_, 'firms_in_window']):,}" for s_ in subs]))
        w("rev12_test3_zero_one", tab(["Notch", "$b$ (SE): 0 empl.", "1 empl.", "2+ empl.", "excess \\%: 0", "1", "2+", "window $n$: 0", "1", "2+"], rows, "lrrrrrrrrr",
            "Difference-in-bunching among loss-making firms by headcount in $t-1$, 2018--2022", "tab:lossheadcount",
            "Firms with a pre-tax margin $\\le 0$ in $t-1$, split by headcount in $t-1$; in 2018--2022 a micro-enterprise without an employee paid 3 percent of revenue and one with an employee 1 percent, so a loss-making firm without an employee paid three times as much to stay below the ceiling, above which it would have paid nothing. Each subgroup is matched at its own quantile in the same control years as Table~\\ref{tab:dibmargin}, with the $t-1$ margin rule applied in the control years; $b$ is excess mass in the five bins below the notch and excess is the implied number of excess firms as a percent of the $\\pm$20\\% window; multinomial bootstrap standard errors, 2,000 draws. The pooled row weights each year by firms in the window. Cells are small: the 0 and 1 groups have 116 to 184 firms in the window and 20 to 32 in the bunching region, so the claim rests on the pooled estimate and the sign across years, not on any one notch, and the gap between the 0 and 2+ groups is not statistically distinguishable.", r"\footnotesize"))
        dd0 = pd.read_csv(f"{OUT}/rev12_test2_differential.csv"); vol = dd0[dd0["sample"].str.startswith("kept employee")]
        z0 = pd.read_csv(f"{OUT}/rev12_test3_zero_vs_one.csv"); z0 = z0[(z0.notch == "pooled 2018-2022") & (z0.subgroup == "headcount t-1: 0")].iloc[0]
        t1 = pd.read_csv(f"{OUT}/rev12_test1_pooled_diff.csv"); t1 = t1[(t1.stat == "pos") & (t1.horizon == 1)]
        m12 = [macro("volExitLow", f"{vol.differential_exit_pp.min():.0f}"), macro("volExitHigh", f"{vol.differential_exit_pp.max():.0f}"), macro("volExitLossN", f"{int(vol.n_loss.min()):,}"),
               macro("zeroEmpB", f"{z0.b:.1f}"), macro("zeroEmpSE", f"{z0.se:.1f}"), macro("profExcessLow", f"{100 * t1['diff'].min():.0f}"), macro("profExcessHigh", f"{100 * t1['diff'].max():.0f}"),
               macro("bunchPosNext", f"{100 * t1.treated.iloc[0]:.0f}"), macro("compPosNextLow", f"{100 * t1.comparison_value.min():.0f}"), macro("compPosNextHigh", f"{100 * t1.comparison_value.max():.0f}"), macro("bunchPosN", f"{int(pd.read_csv(f'{OUT}/rev12_test1_transitions.csv').query('notch == \"pooled 2016-2023\" and group == \"treated\"').n.iloc[0]):,}")]
        open(f"{T}/numbers.tex", "a").write("% rev12 macros (Section 5.3 mechanism paragraph)\n" + "\n".join(m12) + "\n"); print("rev12 macros appended:", len(m12))
    print("rev12 tables written; optoutdiff and lossheadcount are input in Appendix C, the rest are not input anywhere")
rev12_tables()
