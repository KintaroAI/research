PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
CACHE ?= /tmp/tinystories-f146
OUT ?= $(DATA)/exp_00513/001_exchange
F257 ?= $(DATA)/exp_00257/001_corpus
F258 ?= $(DATA)/exp_00258/001_dense
F415 ?= $(DATA)/exp_00415/001_pool
F423 ?= $(DATA)/exp_00423/001_kernel
F420 ?= $(DATA)/exp_00420/001_adapt
F431 ?= $(DATA)/exp_00431/001_distance
F435 ?= $(DATA)/exp_00435/001_length
F452 ?= $(DATA)/exp_00452/001_unseen
F498 ?= $(DATA)/exp_00498/001_fidelity
F508 ?= $(DATA)/exp_00508/001_width
F504 ?= $(DATA)/exp_00504/001_nearest
F499 ?= $(DATA)/exp_00499/001_swap
F496 ?= $(DATA)/exp_00496/001_replay
F433 ?= $(DATA)/exp_00433/001_backward
F228 ?= $(DATA)/exp_00228/001_scatter
F242 ?= $(DATA)/exp_00242/001_transfer
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
INPUTS = "$(OUT)" "$(F257)" "$(CACHE)" "$(F228)" "$(F242)" "$(F258)" "$(F415)" "$(F423)" "$(F420)" "$(F431)" "$(F433)" "$(F435)" "$(F496)" "$(F499)" "$(F452)" "$(F498)" "$(F504)" "$(F508)"
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_recsa_exchange.py
preflight run verify:
	timeout 10800 $(PYTHON) -Bu ../dev/recsa_exchange.py $@ $(INPUTS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/audit513.py "$(OUT)" "$(F257)" "$(F415)" "$(F423)" "$(F420)" "$(F431)" "$(F433)" "$(F435)" "$(F496)" "$(F499)" "$(F452)" "$(F498)" "$(F504)" "$(F508)"
