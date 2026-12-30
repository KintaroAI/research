PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00276/001_open
F257 ?= $(DATA)/exp_00257/001_corpus
F258 ?= $(DATA)/exp_00258/001_dense
F263 ?= $(DATA)/exp_00263/001_recursive
F270 ?= $(DATA)/exp_00270/001_binary
F275 ?= $(DATA)/exp_00275/001_synopsis
ARGS = "$(OUT)" "$(F257)" "$(F258)" "$(F263)" "$(F270)" "$(F275)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_open.py
preflight run verify:
	timeout 2100 $(PYTHON) -Bu ../dev/subword_open.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/audit276.py $(ARGS)
