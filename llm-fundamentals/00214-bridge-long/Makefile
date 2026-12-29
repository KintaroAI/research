PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00214/001_bridge
CACHE ?= /tmp/tinystories-f146
F157 ?= $(DATA)/exp_00157/001_stories
F199 ?= $(DATA)/exp_00199/001_replay
F158 ?= $(DATA)/exp_00158/001_names
F195 ?= $(DATA)/exp_00195/001_recall
F201 ?= $(DATA)/exp_00201/001_pilot
F202 ?= $(DATA)/exp_00202/001_long
F210 ?= $(DATA)/exp_00210/001_span
F213 ?= $(DATA)/exp_00213/001_bridge
SEED ?= 1461
ARM ?= Bridge
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
export CUBLAS_WORKSPACE_CONFIG := :4096:8
INPUTS = "$(OUT)" "$(CACHE)" "$(F157)" "$(F199)" "$(F158)" "$(F195)" "$(F201)" "$(F202)" "$(F210)" "$(F213)"
.PHONY: test preflight fit evaluate verify summarize
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_bridge_long.py
preflight fit evaluate verify summarize:
	timeout 2700 $(PYTHON) -Bu ../dev/bridge_long.py $@ $(INPUTS) $(SEED) $(ARM)
