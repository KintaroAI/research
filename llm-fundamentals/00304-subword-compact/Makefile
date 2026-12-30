PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00304/001_compact
F257 ?= $(DATA)/exp_00257/001_corpus
F278 ?= $(DATA)/exp_00278/001_expanded
F280 ?= $(DATA)/exp_00280/001_trits
F281 ?= $(DATA)/exp_00281/001_matched
F283 ?= $(DATA)/exp_00283/001_bridge
F290 ?= $(DATA)/exp_00290/001_neighbors
ARGS = "$(OUT)" "$(F257)" "$(F278)" "$(F280)" "$(F281)" "$(F283)" "$(F290)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_compact.py
preflight run verify:
	timeout 2100 $(PYTHON) -Bu ../dev/subword_compact.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 2100 $(PYTHON) -B ../dev/audit304.py $(ARGS)
