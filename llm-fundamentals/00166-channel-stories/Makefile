PYTHON ?= ../dev/venv/bin/python
STORE ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(STORE)/exp_00166/001_stories
CACHE ?= $(STORE)/tinystories-146
F165 ?= $(STORE)/exp_00165/001_cost
WIDTH ?= 2048
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= $(if $(filter 2048,$(WIDTH)),1,0)
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
.PHONY: test corpus preflight admit run verify report samples page
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_channel_stories.py
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_channel_samples.py
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_check_channel_stories.py
corpus:
	$(PYTHON) -Bu ../dev/story_corpus.py "$(CACHE)"
preflight:
	$(PYTHON) -Bu ../dev/channel_stories.py setup "$(OUT)" "$(CACHE)" "$(F165)" $(WIDTH)
admit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -Bu ../dev/channel_stories.py combine "$(OUT)" "$(CACHE)" "$(F165)"
run:
	$(PYTHON) -Bu ../dev/channel_stories.py run "$(OUT)" "$(CACHE)" "$(F165)" $(WIDTH)
verify:
	$(PYTHON) -Bu ../dev/check_channel_stories.py verify "$(OUT)" "$(CACHE)" "$(F165)" $(WIDTH)
report:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -Bu ../dev/check_channel_stories.py report "$(OUT)" "$(CACHE)" "$(F165)"
samples:
	$(PYTHON) -Bu ../dev/channel_samples.py "$(OUT)" $(WIDTH)
page:
	$(PYTHON) -Bu ../dev/show_channel_stories.py "$(OUT)"
