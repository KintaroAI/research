PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00290/001_neighbors
F257 ?= $(DATA)/exp_00257/001_corpus
F263 ?= $(DATA)/exp_00263/001_recursive
F268 ?= $(DATA)/exp_00268/001_holdout
F278 ?= $(DATA)/exp_00278/001_expanded
F281 ?= $(DATA)/exp_00281/001_matched
F283 ?= $(DATA)/exp_00283/001_bridge
F284 ?= $(DATA)/exp_00284/001_adapt
F286 ?= $(DATA)/exp_00286/001_keyrate
ARGS = "$(OUT)" "$(F257)" "$(F263)" "$(F268)" "$(F278)" "$(F281)" "$(F283)" "$(F284)" "$(F286)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 3
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_neighbors.py
preflight run verify:
	timeout 1800 $(PYTHON) -Bu ../dev/subword_neighbors.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 1800 $(PYTHON) -B ../dev/audit290.py $(ARGS)
