PYTHON ?= ../dev/venv/bin/python
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00146/001_stories
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
CACHE ?= /tmp/tinystories-f146
.PHONY: preflight run verify sample page
preflight:
	$(PYTHON) -Bu ../dev/story_depth.py setup "$(OUT)" "$(CACHE)"
run:
	$(PYTHON) -Bu ../dev/story_depth.py train "$(OUT)" "$(CACHE)" $(FITS)
verify:
	$(PYTHON) -Bu ../dev/check_story_depth.py "$(OUT)" "$(CACHE)"
sample:
	$(PYTHON) -Bu ../dev/story_sample.py "$(OUT)"
page:
	$(PYTHON) -Bu ../dev/story_view.py "$(OUT)"
.PHONY: attention
attention:
	$(PYTHON) -Bu ../dev/story_attention.py "$(OUT)" "$(CACHE)"
