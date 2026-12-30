PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00367/001_shortbits
F257 ?= $(DATA)/exp_00257/001_corpus
F266 ?= $(DATA)/exp_00266/001_precision
F270 ?= $(DATA)/exp_00270/001_binary
F280 ?= $(DATA)/exp_00280/001_trits
F324 ?= $(DATA)/exp_00324/001_deepcopy
F357 ?= $(DATA)/exp_00357/001_bitdepth
ARGS = "$(OUT)" "$(F257)" "$(F266)" "$(F270)" "$(F280)" "$(F324)" "$(F357)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_shortbits.py
preflight run verify:
	timeout 3300 $(PYTHON) -Bu ../dev/subword_shortbits.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 900 $(PYTHON) -Bu ../dev/audit367.py $(ARGS)
