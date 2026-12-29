PYTHON ?= ../dev/venv/bin/python
STORE ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(STORE)/exp_00169/001_groups
CACHE ?= $(STORE)/tinystories-146
F165 ?= $(STORE)/exp_00165/001_cost
F166 ?= $(STORE)/exp_00166/001_stories
F167 ?= $(STORE)/exp_00167/001_budget
WIDE ?= 2048
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= $(if $(filter 2048,$(WIDE)),1,0)
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
ARGS = "$(OUT)" "$(CACHE)" "$(F165)" "$(F166)" "$(F167)"
.PHONY: test preflight admit run verify report page
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_channel_groups.py
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_channel_group_reference.py
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_check_channel_groups.py
preflight:
	$(PYTHON) -Bu ../dev/channel_groups.py setup $(ARGS) $(WIDE)
admit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -Bu ../dev/channel_groups.py combine $(ARGS)
run:
	$(PYTHON) -Bu ../dev/channel_groups.py run $(ARGS) $(WIDE)
verify:
	$(PYTHON) -Bu ../dev/check_channel_groups.py verify $(ARGS) $(WIDE)
report:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -Bu ../dev/check_channel_groups.py report $(ARGS)
page:
	$(PYTHON) -B ../dev/show_channel_groups.py "$(OUT)"
