PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00324/001_deepcopy
F257 ?= $(DATA)/exp_00257/001_corpus
F279 ?= $(DATA)/exp_00279/001_depth
F314 ?= $(DATA)/exp_00314/001_dose
ARGS = "$(OUT)" "$(F257)" "$(F279)" "$(F314)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_deepcopy.py
preflight run verify:
	timeout 8500 $(PYTHON) -Bu ../dev/subword_deepcopy.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 900 $(PYTHON) -Bu ../dev/audit324.py $(ARGS)
