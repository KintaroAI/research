PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00161/001_stories
CACHE ?= /tmp/tinystories-f146
F156 ?= $(DATA)/exp_00156/001_stories
F157 ?= $(DATA)/exp_00157/001_stories
F159 ?= $(DATA)/exp_00159/001_cost
SEED ?= 1461
UNTIL ?= 2026-12-29T11:49:00+00:00
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
INPUTS = "$(OUT)" "$(CACHE)" "$(F156)" "$(F157)"
.PHONY: test preflight run verify
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_tree_long.py
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_tree_readback.py
preflight:
	$(PYTHON) -Bu ../dev/tree_long.py setup $(INPUTS)
run:
	$(PYTHON) -Bu ../dev/tree_long.py train $(INPUTS) "$(F159)" "$(SEED)" "$(UNTIL)"
verify:
	$(PYTHON) -Bu ../dev/story_precise.py 161 $(INPUTS) "$(F159)"

# Descriptive supplement. Only use verified checkpoints.
.PHONY: samples samples-short
samples samples-short:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -Bu ../dev/tree_samples.py "$(OUT)" "$(F156)" "$(F157)" "$(F159)" $(if $(filter samples-short,$@),--short-only)

# Read saved blocks and model states without running any new predictions.
.PHONY: readback
readback:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/tree_readback.py "$(OUT)" "$(F157)"
