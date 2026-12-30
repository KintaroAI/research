PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00287/001_context
F257 ?= $(DATA)/exp_00257/001_corpus
F263 ?= $(DATA)/exp_00263/001_recursive
F266 ?= $(DATA)/exp_00266/001_precision
F270 ?= $(DATA)/exp_00270/001_binary
F280 ?= $(DATA)/exp_00280/001_trits
F258 ?= $(DATA)/exp_00258/001_dense
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
.PHONY: test preflight run verify audit
test:
	$(PYTHON) -B ../dev/test_subword_context.py
preflight run verify:
	timeout 1500 $(PYTHON) -Bu ../dev/subword_context.py $@ "$(OUT)" "$(F257)" "$(F263)" "$(F266)" "$(F270)" "$(F280)" "$(F258)"
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	timeout 1500 $(PYTHON) -B ../dev/audit287.py "$(OUT)" "$(F257)" "$(F263)" "$(F266)" "$(F270)" "$(F280)" "$(F258)"
