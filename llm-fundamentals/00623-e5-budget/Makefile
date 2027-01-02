BASE ?= $(HOME)/data/research/llm-fundamentals
SHORT ?= $(BASE)/exp_00615/vectors
PRIOR ?= $(BASE)/exp_00622/001_middle
OUT ?= $(BASE)/exp_00623/001_budget
SOURCES ?= $(HOME)/data/research/memory-eval/sources
SPEC=../tasks/00611-e5-budget.json
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=
export MIDDLE_PRIOR=$(PRIOR)
export E5_CACHE=$(SHORT)
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -B
.NOTPARALLEL:
.PHONY: all setup check verify open audit page
all: setup check open audit page
setup:
	$(PY) ../../memory-eval check --sources "$(SOURCES)"
	$(PY) -m unittest e5_memory.test_budget e5_memory.test_middle
check:
	$(PY) -m e5_memory.budget_gate check "$(SOURCES)" "$(OUT)" "$(SPEC)"
verify:
	$(PY) -m e5_memory.budget_gate verify "$(SOURCES)" "$(OUT)" "$(SPEC)"
open: verify
	$(PY) -m e5_memory.budget "$(SOURCES)" "$(OUT)"
audit:
	$(PY) -m e5_memory.budget_audit "$(OUT)"
	$(PY) overlap.py "$(BASE)" "$(OUT)"
page:
	$(PY) page.py "$(OUT)"
