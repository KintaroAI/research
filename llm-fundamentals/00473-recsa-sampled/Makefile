PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
CACHE ?= /tmp/tinystories-f146
OUT ?= $(DATA)/exp_00473/001_sampled
F257 ?= $(DATA)/exp_00257/001_corpus
F258 ?= $(DATA)/exp_00258/001_dense
F415 ?= $(DATA)/exp_00415/001_pool
F423 ?= $(DATA)/exp_00423/001_kernel
F420 ?= $(DATA)/exp_00420/001_adapt
F431 ?= $(DATA)/exp_00431/001_distance
F456 ?= $(DATA)/exp_00456/001_append
F464 ?= $(DATA)/exp_00464/001_compact
F468 ?= $(DATA)/exp_00468/001_rolling
F228 ?= $(DATA)/exp_00228/001_scatter
F242 ?= $(DATA)/exp_00242/001_transfer
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
INPUTS = "$(OUT)" "$(F257)" "$(CACHE)" "$(F228)" "$(F242)" "$(F258)" "$(F415)" "$(F423)" "$(F420)" "$(F431)" "$(F456)" "$(F464)" "$(F468)"
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_recsa_sampled.py
preflight run verify:
	timeout 10800 $(PYTHON) -Bu ../dev/recsa_sampled.py $@ $(INPUTS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/audit473.py "$(OUT)" "$(F468)"
