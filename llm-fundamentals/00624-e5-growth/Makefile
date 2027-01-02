BASE ?= $(HOME)/data/research/llm-fundamentals
SHORT ?= $(BASE)/exp_00615/vectors
WORK ?= $(BASE)/exp_00619/training
OUT ?= $(BASE)/exp_00624/002_disjoint
SOURCES ?= $(HOME)/data/research/memory-eval/sources
SPEC=../tasks/00612-e5-growth.json
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -B
ARGS="$(SHORT)" "$(WORK)" "$(SOURCES)" "$(OUT)" "$(SPEC)"
.NOTPARALLEL:
.PHONY: all setup check verify stream audit page
all: setup check stream audit page
setup:
	$(PY) ../../memory-eval check --sources "$(SOURCES)"
	$(PY) -m unittest e5_memory.test_growth
check:
	$(PY) -m e5_memory.growth_gate check $(ARGS)
verify:
	$(PY) -m e5_memory.growth_gate verify $(ARGS)
stream: verify
	$(PY) -u -m e5_memory.growth_run "$(OUT)"
audit:
	$(PY) -u -m e5_memory.growth_audit "$(OUT)"
	$(PY) -u -m e5_memory.growth_score "$(OUT)"
	$(PY) diagnostics.py "$(OUT)"
page:
	$(PY) page.py "$(OUT)"
