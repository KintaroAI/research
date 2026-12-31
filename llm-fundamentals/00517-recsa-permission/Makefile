PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00517/001_permission
F452 ?= $(DATA)/exp_00452/001_unseen
F516 ?= $(DATA)/exp_00516/001_transferage
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
INPUTS = "$(OUT)" "$(F452)" "$(F516)"
.PHONY: test preflight run verify audit
test:
	$(PYTHON) -B ../dev/test_recsa_permission.py
preflight run verify:
	$(PYTHON) -Bu ../dev/recsa_permission.py $@ $(INPUTS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	$(PYTHON) -B ../dev/audit517.py $(INPUTS)
