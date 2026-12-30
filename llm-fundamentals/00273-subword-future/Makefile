PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00273/001_future
F257 ?= $(DATA)/exp_00257/001_corpus
F259 ?= $(DATA)/exp_00259/001_slots
F260 ?= $(DATA)/exp_00260/001_events
F267 ?= $(DATA)/exp_00267/replay
F269 ?= $(DATA)/exp_00269/001_natural
CACHE ?= /tmp/tinystories-f146
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test preflight run verify audit
test:
	F257_CORPUS="$(F257)" CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_future.py
preflight run verify:
	timeout 1500 $(PYTHON) -Bu ../dev/subword_future.py $@ "$(OUT)" "$(F257)" "$(F259)" "$(F260)" "$(F267)" "$(F269)" "$(CACHE)"
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 1500 $(PYTHON) -B ../dev/audit273.py "$(OUT)" "$(F257)" "$(F259)" "$(F260)" "$(F267)" "$(F269)"
