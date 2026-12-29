PYTHON ?= ../dev/venv/bin/python
STORE ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(STORE)/exp_00173/001_clock
CACHE ?= $(STORE)/tinystories-146
F165 ?= $(STORE)/exp_00165/001_cost
F166 ?= $(STORE)/exp_00166/001_stories
ARGS = "$(OUT)" "$(CACHE)" "$(F165)" "$(F166)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
.PHONY: test corpus preflight run verify samples page figures
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_channel_clock.py
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_channel_samples.py
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_check_channel_clock.py
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_show_channel_clock.py
corpus:
	$(PYTHON) -Bu ../dev/story_corpus.py "$(CACHE)"
preflight:
	$(PYTHON) -Bu ../dev/channel_clock.py setup $(ARGS)
run:
	$(PYTHON) -Bu ../dev/channel_clock.py run $(ARGS)
verify:
	$(PYTHON) -Bu ../dev/check_channel_clock.py $(ARGS)
samples:
	$(PYTHON) -Bu ../dev/channel_clock_samples.py "$(OUT)" "$(F166)"
page:
	$(PYTHON) -Bu ../dev/show_channel_clock.py "$(OUT)" "$(F166)"
figures:
	$(PYTHON) -Bu ../dev/show_channel_clock.py "$(OUT)" "$(F166)" --png
