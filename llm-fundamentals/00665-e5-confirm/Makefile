BASE ?= $(HOME)/data/research/llm-fundamentals
MIXED ?= $(BASE)/exp_00656/001_mixed
CUES ?= $(BASE)/exp_00662/001_cues
OUT ?= $(BASE)/exp_00665/001_confirm
SPEC=../tasks/00653-e5-confirm.json
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -Bu
ARGS="$(MIXED)" "$(CUES)" "$(OUT)" "$(SPEC)"
.NOTPARALLEL:
.PHONY: all setup check rank score audit
all: setup check rank score audit
setup:
	$(PY) ../../memory-eval check
	$(PY) -m unittest e5_memory.cue_confirm
check rank score audit:
	$(PY) -m e5_memory.cue_confirm $@ $(ARGS)
