PYTHON ?= ../dev/venv/bin/python
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00153/001_stories
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
CACHE ?= /tmp/tinystories-f146
F149 ?= $(HOME)/data/research/llm-fundamentals/exp_00149/001_stories
F148 ?= $(HOME)/data/research/llm-fundamentals/exp_00148/001_rate
.PHONY: preflight run verify sample page
preflight:
	$(PYTHON) -Bu ../dev/story_long.py setup "$(OUT)" "$(CACHE)" "$(F149)" "$(F148)"
run:
	$(PYTHON) -Bu ../dev/story_long.py train "$(OUT)" "$(CACHE)" $(FITS)
verify:
	$(PYTHON) -Bu ../dev/check_story_long.py "$(OUT)" "$(CACHE)" "$(F149)" "$(F148)"
sample:
	$(PYTHON) -Bu ../dev/story_long.py sample "$(OUT)"
page:
	$(PYTHON) -Bu ../dev/story_long.py page "$(OUT)"
