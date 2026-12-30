PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00279/001_depth
F257 ?= $(DATA)/exp_00257/001_corpus
F263 ?= $(DATA)/exp_00263/001_recursive
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test preflight run verify audit
test:
	F257_CORPUS="$(F257)" F263_TREE="$(F263)" CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_depth.py
preflight run verify:
	timeout 5400 $(PYTHON) -Bu ../dev/subword_depth.py $@ "$(OUT)" "$(F257)" "$(F263)"
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/audit279.py "$(OUT)" "$(F257)" "$(F263)"
