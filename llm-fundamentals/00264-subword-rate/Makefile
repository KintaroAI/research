PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00264/001_rate
F257 ?= $(DATA)/exp_00257/001_corpus
F262 ?= $(DATA)/exp_00262/001_bits
CACHE ?= /tmp/tinystories-f146
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test preflight run verify audit
test:
	F257_CORPUS="$(F257)" F146_CACHE="$(CACHE)" CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_rate.py
preflight run verify:
	timeout 4500 $(PYTHON) -Bu ../dev/subword_rate.py $@ "$(OUT)" "$(F257)" "$(F262)" "$(CACHE)"
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/audit264.py "$(OUT)" "$(F257)" "$(F262)" "$(CACHE)"
