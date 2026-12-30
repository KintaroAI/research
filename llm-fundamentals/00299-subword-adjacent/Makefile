PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00299/001_adjacent
F257 ?= $(DATA)/exp_00257/001_corpus
F263 ?= $(DATA)/exp_00263/001_recursive
F278 ?= $(DATA)/exp_00278/001_expanded
F290 ?= $(DATA)/exp_00290/001_neighbors
ARGS = "$(OUT)" "$(F257)" "$(F263)" "$(F278)" "$(F290)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 3
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_adjacent.py
preflight run verify:
	timeout 7500 $(PYTHON) -Bu ../dev/subword_adjacent.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 7500 $(PYTHON) -B ../dev/audit299.py $(ARGS)
