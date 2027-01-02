BASE ?= $(HOME)/data/research/llm-fundamentals
SHORT ?= $(BASE)/exp_00615/vectors
RUN ?= $(BASE)/exp_00619/001_routing
WORK ?= $(BASE)/exp_00619/training
PRIOR ?= $(BASE)/exp_00621/001_repairs
OUT ?= $(BASE)/exp_00622/001_middle
SOURCES ?= $(HOME)/data/research/memory-eval/sources
SPEC=../tasks/00610-e5-middle.json
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=
export ROUTE_MODELS=$(RUN)
export MIDDLE_PRIOR=$(PRIOR)
export E5_CACHE=$(SHORT)
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -B
.NOTPARALLEL:
.PHONY: all setup check verify open transfer audit overlap page
all: setup check open transfer audit overlap page
setup:
	$(PY) ../../memory-eval check --sources "$(SOURCES)"
	$(PY) -m unittest e5_memory.test_middle
check:
	$(PY) -m e5_memory.middle_gate check "$(WORK)" "$(SOURCES)" "$(OUT)" "$(SPEC)"
verify:
	$(PY) -m e5_memory.middle_gate verify "$(WORK)" "$(SOURCES)" "$(OUT)" "$(SPEC)"
open: verify
	$(PY) -m e5_memory.middle_open "$(SOURCES)" "$(OUT)"
transfer: verify
	$(PY) -m e5_memory.middle_transfer "$(WORK)" "$(OUT)"
audit:
	$(PY) -m e5_memory.middle_audit "$(OUT)"
overlap:
	$(PY) -m e5_memory.middle_overlap "$(WORK)" "$(OUT)"
page:
	$(PY) page.py "$(OUT)"
