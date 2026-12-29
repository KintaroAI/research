PYTHON ?= ../dev/venv/bin/python
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00156/001_stories
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
CACHE ?= /tmp/tinystories-f146
F149 ?= $(HOME)/data/research/llm-fundamentals/exp_00149/001_stories
F148 ?= $(HOME)/data/research/llm-fundamentals/exp_00148/001_rate
F151 ?= $(HOME)/data/research/llm-fundamentals/exp_00151/001_scale
RUN = $(PYTHON) -Bu ../dev/normalized_stories.py 156
.PHONY: preflight run verify sample page
preflight:
	$(RUN) setup "$(OUT)" "$(CACHE)" "$(F149)" "$(F148)" "$(F151)"
run:
	$(RUN) train "$(OUT)" "$(CACHE)" $(FITS)
verify:
	$(RUN) verify "$(OUT)" "$(CACHE)" "$(F149)" "$(F148)" "$(F151)"
sample:
	$(RUN) sample "$(OUT)"
page:
	$(RUN) page "$(OUT)"
.PHONY: attention
attention:
	$(RUN) attention "$(OUT)" "$(CACHE)"
