PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00235/001_deep
CACHE ?= /tmp/tinystories-f146
F157 ?= $(DATA)/exp_00157/001_stories
F158 ?= $(DATA)/exp_00158/001_names
F228 ?= $(DATA)/exp_00228/001_scatter
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
INPUTS = "$(OUT)" "$(CACHE)" "$(F157)" "$(F158)" "$(F228)"
.PHONY: test prepare preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_deep_names.py
prepare:
	CUDA_VISIBLE_DEVICES="" timeout 900 $(PYTHON) -Bu ../dev/deep_names.py $@ $(INPUTS)
preflight run verify:
	timeout 360 $(PYTHON) -Bu ../dev/deep_names.py $@ $(INPUTS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/audit235.py "$(OUT)"

.PHONY: check_control
check_control:
	$(PYTHON) -Bu ../dev/check_deep_control.py $(INPUTS)
