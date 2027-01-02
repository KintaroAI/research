BASE ?= $(HOME)/data/research/llm-fundamentals
MIXED ?= $(BASE)/exp_00656/001_mixed
CUES ?= $(BASE)/exp_00662/001_cues
CONFIRM ?= $(BASE)/exp_00665/001_confirm
ABSENT ?= $(BASE)/exp_00666/001_absent
OUT ?= $(BASE)/exp_00667/001_colorcheck
SPEC=../tasks/00655-e5-colorcheck.json
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -Bu
ARGS="$(MIXED)" "$(CUES)" "$(CONFIRM)" "$(ABSENT)" "$(OUT)" "$(SPEC)"
.NOTPARALLEL:
.PHONY: all setup check rank score audit
all: setup check rank score audit
setup:
	$(PY) ../../memory-eval check
	$(PY) -m unittest e5_memory.cue_color
check rank score:
	$(PY) -m e5_memory.cue_color $@ $(ARGS)
audit:
	$(PY) -m e5_memory.cue_color_audit $(ARGS)
