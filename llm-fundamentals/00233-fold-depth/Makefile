PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00233/001_depth
CACHE ?= /tmp/tinystories-f146
F157 ?= $(DATA)/exp_00157/001_stories
F223 ?= $(DATA)/exp_00223/001_front
F228 ?= $(DATA)/exp_00228/001_scatter
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
INPUTS = "$(OUT)" "$(CACHE)" "$(F157)" "$(F223)" "$(F228)"
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_fold_depth.py
preflight:
	timeout 135 $(PYTHON) -Bu ../dev/fold_depth.py $@ $(INPUTS)
run:
	timeout 205 $(PYTHON) -Bu ../dev/fold_depth.py $@ $(INPUTS)
verify:
	timeout 260 $(PYTHON) -Bu ../dev/fold_depth.py $@ $(INPUTS)
	$(MAKE) --no-print-directory audit
audit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/audit233.py "$(OUT)"
