PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00227/001_place
CACHE ?= /tmp/tinystories-f146
F157 ?= $(DATA)/exp_00157/001_stories
F158 ?= $(DATA)/exp_00158/001_names
F189 ?= $(DATA)/exp_00189/001_transfer
F195 ?= $(DATA)/exp_00195/001_recall
F210 ?= $(DATA)/exp_00210/001_span
F212 ?= $(DATA)/exp_00212/001_retry
F215 ?= $(DATA)/exp_00215/001_votes
F220 ?= $(DATA)/exp_00220/001_fold
F217 ?= $(DATA)/exp_00217/001_shift
F223 ?= $(DATA)/exp_00223/001_front
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
INPUTS = "$(OUT)" "$(CACHE)" "$(F157)" "$(F158)" "$(F195)" "$(F210)" "$(F215)" "$(F189)" "$(F212)" "$(F220)" "$(F217)" "$(F223)"
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_fold_placement.py
preflight run verify:
	timeout 360 $(PYTHON) -Bu ../dev/fold_placement.py $@ $(INPUTS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/audit227.py "$(OUT)" "$(F217)" "$(F223)"
