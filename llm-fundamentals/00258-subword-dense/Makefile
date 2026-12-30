PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
CACHE ?= /tmp/tinystories-f146
OUT ?= $(DATA)/exp_00258/001_dense
F257 ?= $(DATA)/exp_00257/001_corpus
F228 ?= $(DATA)/exp_00228/001_scatter
F242 ?= $(DATA)/exp_00242/001_transfer
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
INPUTS = "$(OUT)" "$(F257)" "$(CACHE)" "$(F228)" "$(F242)"
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_dense.py
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_pairs.py
preflight run verify:
	timeout 2700 $(PYTHON) -Bu ../dev/subword_dense.py $@ $(INPUTS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/audit258.py "$(OUT)" "$(F257)"
