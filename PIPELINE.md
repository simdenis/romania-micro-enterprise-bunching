# Pipeline map: table -> CSV -> script

Every LaTeX table in `paper/tables/` is written once by `paper/make_tables.py`, from the CSV files listed here. Each CSV is produced by one script in `scripts/`. `paper/tables/numbers.tex` holds the `\newcommand` macros quoted in the text and is written at the end of `make_tables.py` from the same CSVs.

| Table (`tab:` label / file) | Inputs in `outputs/` | Produced by |
|---|---|---|
| `panel` | (panel parquet) |  |
| `crosscheck` | `regime_crosscheck_2023.csv` | `bunching_check.py` |
| `vat` | `rev2_vat_395k.csv`, `vat_bunching_stats.csv` | `checks_round2.py`, `revision2_checks.py` |
| `emp` | `employee_margin.csv`, `employee_transitions_all.csv` | `checks_round2.py`, `checks_round4.py` |
| `emptrans` | `employee_transitions_conditional.csv` | `revision7b_checks.py` |
| `split` | `splitting_by_position.csv`, `splitting_clustered_z.csv` | `clustered_z.py`, `splitting_test.py` |
| `transition` | `rev_transition_placebo.csv` | `revision_checks.py` |
| `splitage` | `rev_splitting_by_age.csv` | `revision_checks.py` |
| `lei` | `rev2_lei_modal_fine.csv` | `revision2_checks.py` |
| `robustextra` | `rev2_quantities.csv`, `rev2_robustness.csv`, `rev3_block_bootstrap.csv` | `revision2_checks.py`, `revision3_checks.py` |
| `elasticity` | `rev3_elasticity.csv` | `revision3_checks.py` |
| `eventstudy` | `rev4_margin_event_study.csv` | `revision4_checks.py` |
| `groups` | `rev4_group_bunching.csv` | `revision4_checks.py` |
| `sector` | `rev4_sector.csv` | `revision4_checks.py` |
| `dib` | `diff_in_bunching.csv`, `diff_in_bunching_counts.csv` | `diff_in_bunching.py`, `diff_in_bunching_counts.py` |
| `controls` | `rev5_control_locations.csv` | `revision5_checks.py` |
| `boundary60k` | `rev5_60k_boundary.csv` | `revision5_checks.py` |
| `eventnarrow` | `rev6_event_study_contemp.csv`, `rev7_did_firststage.csv`, `rev9_event_study_means.csv` | `revision6_checks.py`, `revision7_checks.py`, `revision9_checks.py` |
| `countbased` | `diff_in_bunching.csv`, `rev7_count_based.csv`, `rev7_count_based_placebo.csv` | `diff_in_bunching.py`, `revision7_checks.py`, `revision7b_checks.py` |
| `firststage` | `rev7_did_firststage.csv`, `rev8_firststage_anaf.csv`, `rev9_event_study_means.csv` | `revision7_checks.py`, `revision8_checks.py`, `revision9_checks.py` |
| `fiscal` | `rev9_fiscal_anaf.csv` | `revision9_checks.py` |
| `margins` | `rev7_margins_3pct.csv`, `rev8_margins_lagged.csv` | `revision7_checks.py`, `revision8_checks.py` |
| `dibmargin` | `rev9_dib_by_margin3.csv` | `revision9_checks.py` |
| `robust` | `rev2_quantities.csv`, `rev2_robustness.csv`, `rev3_block_bootstrap.csv`, `rev8_window_counts.csv` | `revision2_checks.py`, `revision3_checks.py`, `revision8_checks.py` |
| `countwide` | `rev8_count_window50.csv` | `revision8_checks.py` |
| `growth` | `rev8_growth_below_summary.csv` | `revision8_checks.py` |
| `boundary60kregime` | `rev8_60k_by_regime.csv` | `revision8_checks.py` |
| `yearend2015` | `rev8_2015_yearend_margins.csv` | `revision8_checks.py` |
| `escape2015` | `rev9_escape_2015.csv` | `revision9_checks.py` |
| `sweep` | `rev10_exclusion_sweep.csv` | `revision10_checks.py` |
| `firststagelegal` | `rev11_firststage_legal_attrition.csv` | `revision11_checks.py` |
| `attrition` | (variables loaded for the previous table) |  |
| `surplusorigin` | `rev11_surplus_origin.csv` | `revision11_checks.py` |
| `yearend2015emp` | `rev11_yearend2015_headcount.csv` | `revision11_checks.py` |

## Run order

`make all` runs the whole pipeline from the distributed panel; `make tables` and `make paper` rebuild the tables and the PDF from existing CSVs. Scripts that need the raw files or the ANAF registry (`build_panel.py`, `build_onrc_links*.py`, part C of `revision8_checks.py`, part A of `revision9_checks.py`) are documented in the README.

| Target | Scripts |
|---|---|
| `estimates` | `bunching_check.py` (regime inference, Figure 2), `diff_in_bunching.py`, `diff_in_bunching_counts.py` |
| `checks` | `checks_round2.py` to `checks_round4.py`, `revision_checks.py`, `revision2_checks.py` to `revision11_checks.py`, `splitting_test.py`, `clustered_z.py`, `strict_controls.py`, `fig_dib_4panel.py` |
| `tables` | `paper/make_tables.py` |
| `paper` | `tectonic -X compile paper/main.tex` |
| `package` | `scripts/build_package.py --no-data` |
