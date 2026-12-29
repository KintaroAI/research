PYTHON ?= ../dev/venv/bin/python
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00149/001_stories
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
CACHE ?= /tmp/tinystories-f146
F146 ?= $(HOME)/data/research/llm-fundamentals/exp_00146/001_stories
F148 ?= $(HOME)/data/research/llm-fundamentals/exp_00148/001_rate
.PHONY: preflight run verify sample page attention
preflight:
	$(PYTHON) -Bu ../dev/story_rate.py setup "$(OUT)" "$(CACHE)" "$(F146)" "$(F148)"
run:
	$(PYTHON) -Bu ../dev/story_rate.py train "$(OUT)" "$(CACHE)" $(FITS)
verify:
	$(PYTHON) -Bu ../dev/story_rate.py verify "$(OUT)" "$(CACHE)" "$(F146)" "$(F148)"
sample:
	$(PYTHON) -Bu ../dev/story_pair.py sample "$(OUT)"
page:
	$(PYTHON) -Bu ../dev/story_pair.py page "$(OUT)" "F149 · Peak rate 0.0003" "The first Dense fit collapsed by 70k. The planned stop applied after one pair."
attention:
	$(PYTHON) -Bu ../dev/story_attention.py "$(OUT)" "$(CACHE)"
.PHONY: layers
layers:
	$(PYTHON) -Bu ../dev/story_layers.py "$(OUT)" "$(CACHE)"
