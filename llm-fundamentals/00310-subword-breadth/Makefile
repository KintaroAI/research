PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00310/001_breadth
F257 ?= $(DATA)/exp_00257/001_corpus
F258 ?= $(DATA)/exp_00258/001_dense
F263 ?= $(DATA)/exp_00263/001_recursive
F284 ?= $(DATA)/exp_00284/001_adapt
F289 ?= $(DATA)/exp_00289/001_preserve
F290 ?= $(DATA)/exp_00290/001_neighbors
F299 ?= $(DATA)/exp_00299/001_adjacent
F303 ?= $(DATA)/exp_00303/001_samepacket
F309 ?= $(DATA)/exp_00309/001_categories
ARGS = "$(OUT)" "$(F257)" "$(F258)" "$(F263)" "$(F284)" "$(F289)" "$(F290)" "$(F299)" "$(F303)" "$(F309)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 3
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_breadth.py
preflight run verify:
	timeout 1800 $(PYTHON) -Bu ../dev/subword_breadth.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 1800 $(PYTHON) -B ../dev/audit310.py $(ARGS)
