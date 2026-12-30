PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00288/001_edits
F257 ?= $(DATA)/exp_00257/001_corpus
F259 ?= $(DATA)/exp_00259/001_slots
F263 ?= $(DATA)/exp_00263/001_recursive
F264 ?= $(DATA)/exp_00264/001_rate
ARGS = "$(OUT)" "$(F257)" "$(F259)" "$(F263)" "$(F264)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 2
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test preflight run verify audit
test:
	F257_CORPUS="$(F257)" CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_edits.py
preflight run verify:
	timeout 2400 $(PYTHON) -Bu ../dev/subword_edits.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 2400 $(PYTHON) -Bu ../dev/audit288.py $(ARGS)
