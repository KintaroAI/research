PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00164/001_layers
CACHE ?= /tmp/tinystories-f146
F156 ?= $(DATA)/exp_00156/001_stories
F158 ?= $(DATA)/exp_00158/001_names
F162 ?= $(DATA)/exp_00162/001_landmarks
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
ARGS = "$(OUT)" "$(CACHE)" "$(F156)" "$(F158)" "$(F162)"
.PHONY: test preflight run verify
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_sparse_layers.py
preflight:
	$(PYTHON) -Bu ../dev/sparse_layers.py setup $(ARGS)
run:
	$(PYTHON) -Bu ../dev/sparse_layers.py run $(ARGS)
verify:
	$(PYTHON) -Bu ../dev/sparse_layers.py verify $(ARGS)

.PHONY: page
page:
	$(PYTHON) -B ../dev/sparse_layers_page.py "$(OUT)"
