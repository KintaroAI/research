PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00238/001_tune
CACHE ?= /tmp/tinystories-f146
F157 ?= $(DATA)/exp_00157/001_stories
F217 ?= $(DATA)/exp_00217/001_shift
F223 ?= $(DATA)/exp_00223/001_front
F227 ?= $(DATA)/exp_00227/001_place
F228 ?= $(DATA)/exp_00228/001_scatter
F230 ?= $(DATA)/exp_00230/001_canopy
F231 ?= $(DATA)/exp_00231/001_tune
F234 ?= $(DATA)/exp_00234/001_window
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
INPUTS = "$(OUT)" "$(CACHE)" "$(F157)" "$(F217)" "$(F223)" "$(F227)" "$(F228)" "$(F230)" "$(F231)" "$(F234)"
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_recent_tune.py
preflight run verify:
	$(PYTHON) -Bu ../dev/recent_tune.py $@ $(INPUTS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/audit238.py "$(OUT)" "$(F217)" "$(F228)" "$(F231)"
