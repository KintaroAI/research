PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00261/001_prior
F257 ?= $(DATA)/exp_00257/001_corpus
F259 ?= $(DATA)/exp_00259/001_slots
F260 ?= $(DATA)/exp_00260/001_events
F258 ?= $(DATA)/exp_00258/001_dense
CACHE ?= /tmp/tinystories-f146
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test preflight run verify audit
test:
	F257_CORPUS="$(F257)" F146_CACHE="$(CACHE)" CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_prior.py
preflight run verify:
	timeout 1800 $(PYTHON) -Bu ../dev/subword_prior.py $@ "$(OUT)" "$(F257)" "$(F258)" "$(F259)" "$(F260)" "$(CACHE)"
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/audit261.py "$(OUT)" "$(F257)" "$(F258)" "$(F259)" "$(F260)" "$(CACHE)"
