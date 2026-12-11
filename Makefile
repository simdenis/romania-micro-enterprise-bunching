# Reproduce the paper from the distributed panel. Run from the project root with the venv active (PY=.venv/bin/python).
PY ?= .venv/bin/python
S = scripts
CHECKS = checks_round2 checks_round3 checks_round4 revision_checks revision2_checks revision3_checks revision4_checks revision5_checks \
         revision6_checks revision7_checks revision7b_checks revision8_checks revision9_checks revision10_checks revision11_checks \
         splitting_test clustered_z strict_controls fig_dib_4panel fig_placebo_hist

.PHONY: all estimates checks tables figures paper package $(CHECKS)

all: estimates checks tables paper

estimates:
	$(PY) $(S)/bunching_check.py
	$(PY) $(S)/diff_in_bunching.py
	$(PY) $(S)/diff_in_bunching_counts.py

checks: $(CHECKS)
$(CHECKS):
	$(PY) $(S)/$@.py

tables:
	$(PY) paper/make_tables.py

# Figure 5 reads the stored event-study outputs and checks them against Table 4, so it runs after the tables.
figures: tables
	$(PY) $(S)/fig_event_study.py

paper: figures
	cd paper && tectonic -X compile main.tex && tectonic -X compile online_appendix.tex && cd note_size_rules && tectonic -X compile note.tex

package:
	$(PY) $(S)/build_package.py --no-data
