PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00280/001_trits
F257 ?= $(DATA)/exp_00257/001_corpus
F263 ?= $(DATA)/exp_00263/001_recursive
F270 ?= $(DATA)/exp_00270/001_binary
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_trits.py
preflight run verify:
	timeout 5100 $(PYTHON) -Bu ../dev/subword_trits.py $@ "$(OUT)" "$(F257)" "$(F263)" "$(F270)"
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/audit280.py "$(OUT)" "$(F257)" "$(F263)" "$(F270)"
