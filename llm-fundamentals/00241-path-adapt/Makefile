PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00241/001_adapt
CACHE ?= /tmp/tinystories-f146
F157 ?= $(DATA)/exp_00157/001_stories
F217 ?= $(DATA)/exp_00217/001_shift
F227 ?= $(DATA)/exp_00227/001_place
F228 ?= $(DATA)/exp_00228/001_scatter
F231 ?= $(DATA)/exp_00231/001_tune
F236 ?= $(DATA)/exp_00236/001_paths
F238 ?= $(DATA)/exp_00238/001_tune
F239 ?= $(DATA)/exp_00239/001_fidelity
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
INPUTS = "$(OUT)" "$(CACHE)" "$(F157)" "$(F217)" "$(F227)" "$(F228)" "$(F231)" "$(F236)" "$(F238)" "$(F239)"
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_path_adapt.py
preflight run verify:
	timeout 600 $(PYTHON) -Bu ../dev/path_adapt.py $@ $(INPUTS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/audit241.py "$(OUT)" "$(F231)" "$(F238)"
