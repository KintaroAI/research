PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00307/001_descent
F257 ?= $(DATA)/exp_00257/001_corpus

F263 ?= $(DATA)/exp_00263/001_recursive
F284 ?= $(DATA)/exp_00284/001_adapt
F289 ?= $(DATA)/exp_00289/001_preserve
F290 ?= $(DATA)/exp_00290/001_neighbors
F303 ?= $(DATA)/exp_00303/001_samepacket
ARGS = "$(OUT)" "$(F257)" "$(F263)" "$(F284)" "$(F289)" "$(F290)" "$(F303)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 1
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_descent.py
preflight run verify:
	timeout 1800 $(PYTHON) -Bu ../dev/subword_descent.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 1800 $(PYTHON) -B ../dev/audit307.py $(ARGS)
