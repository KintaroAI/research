PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
CACHE ?= /tmp/tinystories-f146
OUT ?= $(DATA)/exp_00465/001_permit
F257 ?= $(DATA)/exp_00257/001_corpus
F258 ?= $(DATA)/exp_00258/001_dense
F415 ?= $(DATA)/exp_00415/001_pool
F423 ?= $(DATA)/exp_00423/001_kernel
F420 ?= $(DATA)/exp_00420/001_adapt
F431 ?= $(DATA)/exp_00431/001_distance
F438 ?= $(DATA)/exp_00438/001_force
F441 ?= $(DATA)/exp_00441/001_locate
F445 ?= $(DATA)/exp_00445/001_reread
F448 ?= $(DATA)/exp_00448/001_accept
F450 ?= $(DATA)/exp_00450/001_near
F452 ?= $(DATA)/exp_00452/001_unseen
F459 ?= $(DATA)/exp_00459/001_ordinary
F462 ?= $(DATA)/exp_00462/001_limit
F446 ?= $(DATA)/exp_00446/001_resume
F228 ?= $(DATA)/exp_00228/001_scatter
F242 ?= $(DATA)/exp_00242/001_transfer
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
INPUTS = "$(OUT)" "$(F257)" "$(CACHE)" "$(F228)" "$(F242)" "$(F258)" "$(F415)" "$(F423)" "$(F420)" "$(F431)" "$(F438)" "$(F441)" "$(F445)" "$(F448)" "$(F450)" "$(F452)" "$(F459)" "$(F462)" "$(F446)"
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_recsa_permit.py
preflight run verify:
	timeout 7200 $(PYTHON) -Bu ../dev/recsa_permit.py $@ $(INPUTS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/audit465.py "$(OUT)" "$(F257)" "$(F441)" "$(F452)" "$(F459)" "$(F462)" "$(F446)"
