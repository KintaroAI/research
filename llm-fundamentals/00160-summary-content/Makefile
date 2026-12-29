PYTHON ?= ../dev/venv/bin/python
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00160/001_content
CACHE ?= /tmp/tinystories-f146
F156 ?= $(HOME)/data/research/llm-fundamentals/exp_00156/001_stories
F157 ?= $(HOME)/data/research/llm-fundamentals/exp_00157/001_stories
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
INPUTS = "$(OUT)" "$(CACHE)" "$(F156)" "$(F157)"
.PHONY: test preflight run verify
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_summary_content.py
preflight:
	$(PYTHON) -Bu ../dev/summary_content.py setup $(INPUTS)
run:
	$(PYTHON) -Bu ../dev/summary_content.py run $(INPUTS)
verify:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -Bu ../dev/check_summary_content.py $(INPUTS)
