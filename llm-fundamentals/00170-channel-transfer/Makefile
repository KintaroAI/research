PYTHON ?= ../dev/venv/bin/python
STORE ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(STORE)/exp_00170/001_transfer
F166 ?= $(STORE)/exp_00166/001_stories
F167 ?= $(STORE)/exp_00167/001_budget
F168 ?= $(STORE)/exp_00168/001_names
F169 ?= $(STORE)/exp_00169/001_groups
CACHE ?= $(STORE)/tinystories-146
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
ARGS = "$(OUT)" "$(CACHE)" "$(F166)" "$(F167)" "$(F168)" "$(F169)"
.PHONY: test preflight run verify report page
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_channel_transfer_inputs.py
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_channel_transfer.py
preflight run verify:
	$(PYTHON) -Bu ../dev/channel_transfer.py $@ $(ARGS)
report:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -Bu ../dev/channel_transfer.py report $(ARGS)
page:
	$(PYTHON) -B ../dev/show_channel_transfer.py "$(OUT)"

.PHONY: spellings
spellings:
	$(PYTHON) -B ../dev/channel_spelling_errors.py "$(OUT)"
