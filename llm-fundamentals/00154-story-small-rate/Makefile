PYTHON ?= ../dev/venv/bin/python
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00154/001_stories
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
CACHE ?= /tmp/tinystories-f146
F149 ?= $(HOME)/data/research/llm-fundamentals/exp_00149/001_stories
.PHONY: preflight run verify sample page attention
preflight:
	$(PYTHON) -Bu ../dev/story_small_rate.py setup "$(OUT)" "$(CACHE)" "$(F149)"
run:
	$(PYTHON) -Bu ../dev/story_small_rate.py train "$(OUT)" "$(CACHE)" $(FITS)
verify:
	$(PYTHON) -Bu ../dev/story_small_rate.py verify "$(OUT)" "$(CACHE)" "$(F149)"
sample:
	$(PYTHON) -Bu ../dev/story_pair.py sample "$(OUT)"
page:
	$(PYTHON) -Bu ../dev/story_pair.py page "$(OUT)" "F154 · Peak rate 0.00012" "Matched training and initializations with 40% of the F149 learning rate."
attention:
	$(PYTHON) -Bu ../dev/story_attention.py "$(OUT)" "$(CACHE)"
