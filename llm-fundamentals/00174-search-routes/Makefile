PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00174/001_routes
CACHE ?= /tmp/tinystories-f146
F157 ?= $(DATA)/exp_00157/001_stories
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
INPUTS = "$(OUT)" "$(CACHE)" "$(F157)"
.PHONY: test preflight run verify
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_search_scalar.py
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_search_routes.py
preflight run verify:
	$(PYTHON) -Bu ../dev/search_routes.py $@ $(INPUTS)
.PHONY: page
page:
	$(PYTHON) -Bu ../dev/show_search.py $(INPUTS)
