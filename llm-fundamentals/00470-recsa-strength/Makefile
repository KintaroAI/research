PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00470/001_strength
F441 ?= $(DATA)/exp_00441/001_locate
F452 ?= $(DATA)/exp_00452/001_unseen
F459 ?= $(DATA)/exp_00459/001_ordinary
F462 ?= $(DATA)/exp_00462/001_limit
F465 ?= $(DATA)/exp_00465/001_permit
override export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
INPUTS = "$(OUT)" "$(F441)" "$(F452)" "$(F459)" "$(F462)" "$(F465)"
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_recsa_strength.py
preflight run verify:
	timeout 7200 $(PYTHON) -Bu ../dev/recsa_strength.py $@ $(INPUTS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	$(PYTHON) -B ../dev/audit470.py $(INPUTS)
