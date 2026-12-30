PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00311/001_recheck
F257 ?= $(DATA)/exp_00257/001_corpus
F259 ?= $(DATA)/exp_00259/001_slots
F263 ?= $(DATA)/exp_00263/001_recursive
F264 ?= $(DATA)/exp_00264/001_rate
F279 ?= $(DATA)/exp_00279/001_depth
F281 ?= $(DATA)/exp_00281/001_matched
F289 ?= $(DATA)/exp_00289/001_preserve
F290 ?= $(DATA)/exp_00290/001_neighbors
F294 ?= $(DATA)/exp_00294/001_reopen
F303 ?= $(DATA)/exp_00303/001_samepacket
F306 ?= $(DATA)/exp_00306/001_symbols
ARGS = "$(OUT)" "$(F257)" "$(F259)" "$(F263)" "$(F264)" "$(F279)" "$(F281)" "$(F289)" "$(F290)" "$(F294)" "$(F303)" "$(F306)"
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
.PHONY: test preflight run verify audit
test:
	timeout 1200 $(PYTHON) -B ../dev/test_subword_recheck.py
preflight run verify:
	timeout 1200 $(PYTHON) -Bu ../dev/subword_recheck.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	timeout 1200 $(PYTHON) -B ../dev/audit311.py $(ARGS)
