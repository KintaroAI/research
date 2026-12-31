PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
CACHE ?= /tmp/tinystories-f146
OUT ?= $(DATA)/exp_00494/001_delegate
F257 ?= $(DATA)/exp_00257/001_corpus
F258 ?= $(DATA)/exp_00258/001_dense
F415 ?= $(DATA)/exp_00415/001_pool
F423 ?= $(DATA)/exp_00423/001_kernel
F420 ?= $(DATA)/exp_00420/001_adapt
F431 ?= $(DATA)/exp_00431/001_distance
F438 ?= $(DATA)/exp_00438/001_force
F461 ?= $(DATA)/exp_00461/001_address
F441 ?= $(DATA)/exp_00441/001_locate
F452 ?= $(DATA)/exp_00452/001_unseen
F489 ?= $(DATA)/exp_00489/001_relay
F228 ?= $(DATA)/exp_00228/001_scatter
F242 ?= $(DATA)/exp_00242/001_transfer
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
INPUTS = "$(OUT)" "$(F257)" "$(CACHE)" "$(F228)" "$(F242)" "$(F258)" "$(F415)" "$(F423)" "$(F420)" "$(F431)" "$(F438)" "$(F461)" "$(F441)" "$(F452)" "$(F489)"
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_recsa_delegate.py
preflight run verify:
	timeout 7200 $(PYTHON) -Bu ../dev/recsa_delegate.py $@ $(INPUTS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/audit494.py "$(OUT)" "$(F257)" "$(F415)" "$(F423)" "$(F420)" "$(F431)" "$(F438)" "$(F461)" "$(F441)" "$(F452)" "$(F489)"
