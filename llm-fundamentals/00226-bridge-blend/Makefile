PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00226/001_blend
CACHE ?= /tmp/tinystories-f146
F158 ?= $(DATA)/exp_00158/001_names
F195 ?= $(DATA)/exp_00195/001_recall
F202 ?= $(DATA)/exp_00202/001_long
F214 ?= $(DATA)/exp_00214/001_bridge
F217 ?= $(DATA)/exp_00217/001_shift
F221 ?= $(DATA)/exp_00221/001_place
F225 ?= $(DATA)/exp_00225/001_reopen
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export CUDA_VISIBLE_DEVICES :=
INPUTS = "$(OUT)" "$(F225)" "$(CACHE)" "$(F158)" "$(F195)" "$(F202)" "$(F214)" "$(F217)" "$(F221)"
.PHONY: test preflight run verify
test:
	$(PYTHON) -B ../dev/test_bridge_blend.py
preflight run verify:
	timeout 90 $(PYTHON) -Bu ../dev/bridge_blend.py $@ $(INPUTS)
