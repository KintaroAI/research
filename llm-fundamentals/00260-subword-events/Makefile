PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00260/001_events
F257 ?= $(DATA)/exp_00257/001_corpus
F259 ?= $(DATA)/exp_00259/001_slots
CACHE ?= /tmp/tinystories-f146
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test preflight run verify audit
test:
	F257_CORPUS="$(F257)" F146_CACHE="$(CACHE)" CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_events.py
preflight run verify:
	timeout 1800 $(PYTHON) -Bu ../dev/subword_events_run.py $@ "$(OUT)" "$(F257)" "$(F259)" "$(CACHE)"
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/audit260.py "$(OUT)" "$(F257)" "$(F259)" "$(CACHE)"
