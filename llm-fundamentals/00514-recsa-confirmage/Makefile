PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
CACHE ?= /tmp/tinystories-f146
OUT ?= $(DATA)/exp_00514/001_confirmage
F257 ?= $(DATA)/exp_00257/001_corpus
F258 ?= $(DATA)/exp_00258/001_dense
F415 ?= $(DATA)/exp_00415/001_pool
F423 ?= $(DATA)/exp_00423/001_kernel
F420 ?= $(DATA)/exp_00420/001_adapt
F431 ?= $(DATA)/exp_00431/001_distance
F435 ?= $(DATA)/exp_00435/001_length
F505 ?= $(DATA)/exp_00505/001_frontier
F506 ?= $(DATA)/exp_00506/001_aging
F510 ?= $(DATA)/exp_00510/001_reopen
F452 ?= $(DATA)/exp_00452/001_unseen
F494 ?= $(DATA)/exp_00494/001_delegate
F511 ?= $(DATA)/exp_00511/001_fixedage
F503 ?= $(DATA)/exp_00503/001_position
F492 ?= $(DATA)/exp_00492/001_tail
F480 ?= $(DATA)/exp_00480/001_layerwise
F433 ?= $(DATA)/exp_00433/001_backward
F228 ?= $(DATA)/exp_00228/001_scatter
F242 ?= $(DATA)/exp_00242/001_transfer
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
INPUTS = "$(OUT)" "$(F257)" "$(CACHE)" "$(F228)" "$(F242)" "$(F258)" "$(F415)" "$(F423)" "$(F420)" "$(F431)" "$(F433)" "$(F435)" "$(F480)" "$(F492)" "$(F503)" "$(F505)" "$(F506)" "$(F510)" "$(F452)" "$(F494)" "$(F511)"
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_recsa_confirmage.py
preflight run verify:
	timeout 10800 $(PYTHON) -Bu ../dev/recsa_confirmage.py $@ $(INPUTS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/audit514.py "$(OUT)" "$(F257)" "$(F415)" "$(F423)" "$(F420)" "$(F431)" "$(F433)" "$(F435)" "$(F480)" "$(F492)" "$(F503)" "$(F505)" "$(F506)" "$(F510)" "$(F452)" "$(F494)" "$(F511)"
