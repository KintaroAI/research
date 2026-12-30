PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00293/001_prefix
F257 ?= $(DATA)/exp_00257/001_corpus
CACHE ?= /tmp/tinystories-f146
F228 ?= $(DATA)/exp_00228/001_scatter
F242 ?= $(DATA)/exp_00242/001_transfer
F258 ?= $(DATA)/exp_00258/001_dense
F280 ?= $(DATA)/exp_00280/001_trits
F263 ?= $(DATA)/exp_00263/001_recursive
F284 ?= $(DATA)/exp_00284/001_adapt
ARGS = "$(OUT)" "$(F257)" "$(F258)" "$(F263)" "$(F280)" "$(F284)" "$(CACHE)" "$(F228)" "$(F242)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_prefix.py
preflight run verify:
	timeout 6300 $(PYTHON) -Bu ../dev/subword_prefix.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 6300 $(PYTHON) -B ../dev/audit293.py $(ARGS)
