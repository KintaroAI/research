PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00327/001_sibling
F257 ?= $(DATA)/exp_00257/001_corpus
F313 ?= $(DATA)/exp_00313/001_filtered
F314 ?= $(DATA)/exp_00314/001_dose
ARGS = "$(OUT)" "$(F257)" "$(F313)" "$(F314)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_sibling.py
preflight run verify:
	timeout 7200 $(PYTHON) -Bu ../dev/subword_sibling.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 1200 $(PYTHON) -B ../dev/audit327.py $(ARGS)
