PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00202/001_long
CACHE ?= /tmp/tinystories-f146
F157 ?= $(DATA)/exp_00157/001_stories
F199 ?= $(DATA)/exp_00199/001_replay
F158 ?= $(DATA)/exp_00158/001_names
F195 ?= $(DATA)/exp_00195/001_recall
F201 ?= $(DATA)/exp_00201/001_pilot
SEED ?= 1461
ARM ?= Dense
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= $(if $(filter 1461,$(SEED)),1,0)
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
export CUBLAS_WORKSPACE_CONFIG := :4096:8
INPUTS = "$(OUT)" "$(CACHE)" "$(F157)" "$(F199)" "$(F158)" "$(F195)" "$(F201)"
.PHONY: test device preflight fit evaluate verify summarize
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_branch_long.py
device preflight fit evaluate verify summarize:
	timeout 5100 $(PYTHON) -Bu ../dev/branch_long.py $@ $(INPUTS) $(SEED) $(ARM)
