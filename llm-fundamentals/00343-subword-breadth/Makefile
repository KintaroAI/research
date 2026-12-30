PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00343/001_breadth
F257 ?= $(DATA)/exp_00257/001_corpus
F266 ?= $(DATA)/exp_00266/001_precision
F324 ?= $(DATA)/exp_00324/001_deepcopy
ARGS = "$(OUT)" "$(F257)" "$(F266)" "$(F324)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_fixedbytes.py
preflight run verify:
	timeout 1200 $(PYTHON) -Bu ../dev/subword_fixedbytes.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 900 $(PYTHON) -Bu ../dev/audit343.py $(ARGS)
