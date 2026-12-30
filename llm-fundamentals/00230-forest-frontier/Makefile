PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00230/001_canopy
CACHE ?= /tmp/tinystories-f146
F157 ?= $(DATA)/exp_00157/001_stories
F158 ?= $(DATA)/exp_00158/001_names
F195 ?= $(DATA)/exp_00195/001_recall
F212 ?= $(DATA)/exp_00212/001_retry
F217 ?= $(DATA)/exp_00217/001_shift
F223 ?= $(DATA)/exp_00223/001_front
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
.PHONY: test preflight run verify
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_forest_frontier.py
preflight run verify:
	timeout 600 $(PYTHON) -Bu ../dev/forest_frontier.py $@ "$(OUT)" "$(CACHE)" "$(F157)" "$(F158)" "$(F195)" "$(F212)" "$(F217)" "$(F223)"
