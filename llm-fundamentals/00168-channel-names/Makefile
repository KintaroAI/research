PYTHON ?= ../dev/venv/bin/python
STORE ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(STORE)/exp_00168/001_names
F158 ?= $(STORE)/exp_00158/001_names
F166 ?= $(STORE)/exp_00166/001_stories
F167 ?= $(STORE)/exp_00167/001_budget
WIDE ?= 2048
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= $(if $(filter 2048,$(WIDE)),1,0)
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
ARGS = "$(OUT)" "$(F158)" "$(F166)" "$(F167)"
.PHONY: test inputs preflight admit run verify report page
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_channel_names.py
inputs:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -Bu ../dev/channel_names.py inputs $(ARGS)
preflight:
	$(PYTHON) -Bu ../dev/channel_names.py setup $(ARGS) $(WIDE)
admit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -Bu ../dev/channel_names.py combine $(ARGS)
run:
	$(PYTHON) -Bu ../dev/channel_names.py run $(ARGS) $(WIDE)
verify:
	$(PYTHON) -Bu ../dev/channel_names.py verify $(ARGS) $(WIDE)
report:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -Bu ../dev/channel_names.py report $(ARGS)
page:
	$(PYTHON) -B ../dev/show_channel_names.py "$(OUT)"
