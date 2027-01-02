BASE ?= $(HOME)/data/research/llm-fundamentals
ROOTS ?= $(BASE)/exp_00668/001_roles
OUT ?= $(BASE)/exp_00669/001_geometry
SPEC=../tasks/00657-event-geometry.json
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -Bu
.NOTPARALLEL:
.PHONY: all check fit audit
all: check fit audit
check fit audit:
	$(PY) -m event_memory.geometry $@ "$(ROOTS)" "$(OUT)" "$(SPEC)"
