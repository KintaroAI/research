PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00502/001_namecheck
F257 ?= $(DATA)/exp_00257/001_corpus
F435 ?= $(DATA)/exp_00435/001_length
F496 ?= $(DATA)/exp_00496/001_replay
F498 ?= $(DATA)/exp_00498/001_fidelity
F431 ?= $(DATA)/exp_00431/001_distance
F228 ?= $(DATA)/exp_00228/001_scatter
F242 ?= $(DATA)/exp_00242/001_transfer
F258 ?= $(DATA)/exp_00258/001_dense
CACHE ?= /tmp/tinystories-f146
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
INPUTS = "$(OUT)" "$(F257)" "$(F435)" "$(F496)" "$(F498)" "$(F431)" "$(F258)" "$(F228)" "$(F242)" "$(CACHE)"
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_namecheck.py
preflight run verify:
	timeout 1100 $(PYTHON) -Bu ../dev/subword_namecheck.py $@ $(INPUTS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/audit502.py $(INPUTS)
