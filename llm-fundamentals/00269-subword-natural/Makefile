PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00269/001_natural
F257 ?= $(DATA)/exp_00257/001_corpus
F258 ?= $(DATA)/exp_00258/001_dense
F259 ?= $(DATA)/exp_00259/001_slots
F261 ?= $(DATA)/exp_00261/001_prior
F262 ?= $(DATA)/exp_00262/001_bits
F268 ?= $(DATA)/exp_00268/001_holdout
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test preflight run verify audit
test:
	F257_CORPUS="$(F257)" F268_PANEL="$(F268)" CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_natural.py
preflight run verify:
	timeout 1800 $(PYTHON) -Bu ../dev/subword_natural.py $@ "$(OUT)" "$(F257)" "$(F258)" "$(F259)" "$(F261)" "$(F262)" "$(F268)"
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/audit269.py "$(OUT)" "$(F257)" "$(F258)" "$(F259)" "$(F261)" "$(F262)" "$(F268)"
