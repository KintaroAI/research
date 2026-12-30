PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00272/001_categorical
F257 ?= $(DATA)/exp_00257/001_corpus
F264 ?= $(DATA)/exp_00264/001_rate
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_categorical.py
preflight run verify:
	timeout 4800 $(PYTHON) -Bu ../dev/subword_categorical.py $@ "$(OUT)" "$(F257)" "$(F264)"
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/audit272.py "$(OUT)" "$(F257)" "$(F264)"
