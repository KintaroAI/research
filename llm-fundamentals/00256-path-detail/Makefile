PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00256/001_detail
CACHE ?= /tmp/tinystories-f146
F157 ?= $(DATA)/exp_00157/001_stories
F242 ?= $(DATA)/exp_00242/001_transfer
F251 ?= $(DATA)/exp_00251/001_hit
F255 ?= $(DATA)/exp_00255/001_values
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
INPUTS = "$(OUT)" "$(CACHE)" "$(F157)" "$(F242)" "$(F251)" "$(F255)"
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_path_detail.py
preflight run verify:
	timeout 600 $(PYTHON) -Bu ../dev/path_detail.py $@ $(INPUTS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/audit256.py "$(OUT)" "$(F242)" "$(F251)" "$(F255)"
