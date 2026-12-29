PYTHON ?= ../dev/venv/bin/python
STORE ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(STORE)/exp_00172/001_neighbors
F166 ?= $(STORE)/exp_00166/001_stories
F167 ?= $(STORE)/exp_00167/001_budget
F168 ?= $(STORE)/exp_00168/001_names
F169 ?= $(STORE)/exp_00169/001_groups
F170 ?= $(STORE)/exp_00170/001_transfer
F171 ?= $(STORE)/exp_00171/001_latency
CACHE ?= $(STORE)/tinystories-146
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
ARGS = "$(OUT)" "$(CACHE)" "$(F166)" "$(F167)" "$(F168)" "$(F169)" "$(F170)" "$(F171)"
.PHONY: test preflight run verify page
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_channel_kv.py
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_channel_neighbors.py
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_check_channel_neighbors.py
preflight run:
	$(PYTHON) -Bu ../dev/channel_neighbors.py $@ $(ARGS)
verify:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -Bu ../dev/check_channel_neighbors.py "$(OUT)"
page:
	$(PYTHON) -B ../dev/show_channel_neighbors.py "$(OUT)"
