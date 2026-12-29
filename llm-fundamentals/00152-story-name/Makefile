PYTHON ?= ../dev/venv/bin/python
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00152/001_names
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
F149 ?= $(HOME)/data/research/llm-fundamentals/exp_00149/001_stories
.PHONY: preflight run verify page
preflight:
	$(PYTHON) -Bu ../dev/story_name.py setup "$(OUT)" "$(F149)"
run:
	$(PYTHON) -Bu ../dev/story_name.py run "$(OUT)" "$(F149)"
verify:
	$(PYTHON) -Bu ../dev/check_story_name.py "$(OUT)" "$(F149)"
page:
	$(PYTHON) -Bu ../dev/story_name_page.py "$(OUT)"
