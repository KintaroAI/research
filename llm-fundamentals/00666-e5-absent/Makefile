BASE ?= $(HOME)/data/research/llm-fundamentals
MIXED ?= $(BASE)/exp_00656/001_mixed
CUES ?= $(BASE)/exp_00662/001_cues
CONFIRM ?= $(BASE)/exp_00665/001_confirm
OUT ?= $(BASE)/exp_00666/001_absent
SPEC=../tasks/00654-e5-absent.json
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -Bu
ARGS="$(MIXED)" "$(CUES)" "$(CONFIRM)" "$(OUT)" "$(SPEC)"
.NOTPARALLEL:
.PHONY: all setup check rank score audit
all: setup check rank score audit
setup:
	$(PY) ../../memory-eval check
	$(PY) -m unittest e5_memory.cue_absent
check rank score:
	$(PY) -m e5_memory.cue_absent $@ $(ARGS)
audit:
	$(PY) -m e5_memory.cue_absent_audit $(ARGS)

.PHONY: page
page:
	$(PY) -m e5_memory.absent_page "$(MIXED)" "$(CUES)" "$(OUT)" "$(OUT)/index.html"
