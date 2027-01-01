BASE ?= $(HOME)/data/research/llm-fundamentals
SHORT ?= $(BASE)/exp_00615/vectors
RUN ?= $(BASE)/exp_00619/001_routing
WORK ?= $(BASE)/exp_00619/training
OUT ?= $(BASE)/exp_00620/001_geometry
SOURCES ?= $(HOME)/data/research/memory-eval/sources
SPEC=../tasks/00608-e5-geometry.json
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export ROUTE_MODELS=$(RUN)
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -B
ARGS="$(SHORT)" "$(WORK)" "$(SOURCES)" "$(OUT)" "$(SPEC)"
.NOTPARALLEL:
.PHONY: all setup check measure verify page
all: setup check measure verify page
setup:
	$(PY) ../../memory-eval check --sources "$(SOURCES)"
	$(PY) -m unittest e5_memory.test_geometry
check:
	$(PY) -m e5_memory.geometry check $(ARGS)
measure:
	$(PY) -m e5_memory.geometry measure $(ARGS)
verify:
	$(PY) -m e5_memory.verify_geometry $(ARGS)
page:
	$(PY) page.py "$(OUT)"
