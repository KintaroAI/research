PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00292/001_integrity
F257 ?= $(DATA)/exp_00257/001_corpus
F259 ?= $(DATA)/exp_00259/001_slots
F263 ?= $(DATA)/exp_00263/001_recursive
F279 ?= $(DATA)/exp_00279/001_depth
ARGS = "$(OUT)" "$(F257)" "$(F259)" "$(F263)" "$(F279)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 2
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test preflight run verify audit
test:
	F257_CORPUS="$(F257)" CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_integrity.py
preflight run verify:
	timeout 900 $(PYTHON) -Bu ../dev/subword_integrity.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 900 $(PYTHON) -Bu ../dev/audit292.py $(ARGS)
