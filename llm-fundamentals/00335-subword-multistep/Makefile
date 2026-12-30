PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00335/001_multistep
F257 ?= $(DATA)/exp_00257/001_corpus
F279 ?= $(DATA)/exp_00279/001_depth
F314 ?= $(DATA)/exp_00314/001_dose
F324 ?= $(DATA)/exp_00324/001_deepcopy
ARGS = "$(OUT)" "$(F257)" "$(F279)" "$(F314)" "$(F324)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_multistep.py
preflight run verify:
	timeout 4650 $(PYTHON) -Bu ../dev/subword_multistep.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 900 $(PYTHON) -Bu ../dev/audit335.py $(ARGS)
