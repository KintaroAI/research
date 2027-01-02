BASE ?= $(HOME)/data/research/llm-fundamentals
SHORT ?= $(BASE)/exp_00615/vectors
RUN ?= $(BASE)/exp_00619/001_routing
WORK ?= $(BASE)/exp_00619/training
REF ?= $(BASE)/exp_00620/001_geometry
OUT ?= $(BASE)/exp_00621/001_repairs
SOURCES ?= $(HOME)/data/research/memory-eval/sources
SPEC=../tasks/00609-e5-repair.json
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export ROUTE_MODELS=$(RUN)
export REPAIR_MODELS=$(OUT)
export E5_CACHE=$(SHORT)
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -B
.NOTPARALLEL:
.PHONY: all setup check train transfer open geometry audit page
all: setup check train transfer open geometry audit page
setup:
	$(PY) ../../memory-eval check --sources "$(SOURCES)"
	$(PY) -m unittest e5_memory.test_repair
check:
	$(PY) -m e5_memory.repair_gate "$(WORK)" "$(SOURCES)" "$(OUT)" "$(SPEC)"
train:
	$(PY) -m e5_memory.repair_learn "$(WORK)" "$(OUT)" "$(SPEC)"
transfer:
	$(PY) -m e5_memory.trial_transfer "$(WORK)" "$(OUT)"
open:
	$(PY) -m e5_memory.trial_open "$(SOURCES)" "$(OUT)"
geometry:
	$(PY) -m e5_memory.repair_geometry "$(SOURCES)" "$(REF)" "$(OUT)"
audit:
	$(PY) -m e5_memory.repair_audit "$(WORK)" "$(OUT)" "$(SPEC)"
page:
	$(PY) page.py "$(OUT)"
