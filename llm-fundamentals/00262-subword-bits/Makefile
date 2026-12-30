PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00262/001_bits
F257 ?= $(DATA)/exp_00257/001_corpus
F259 ?= $(DATA)/exp_00259/001_slots
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_bits.py
preflight run verify:
	timeout 1800 $(PYTHON) -Bu ../dev/subword_bits.py $@ "$(OUT)" "$(F257)" "$(F259)"
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/audit262.py "$(OUT)" "$(F257)" "$(F259)"
