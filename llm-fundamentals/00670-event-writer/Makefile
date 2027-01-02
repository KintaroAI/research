BASE ?= $(HOME)/data/research/llm-fundamentals
INPUT ?= $(BASE)
ROOTS ?= $(BASE)/exp_00668/001_roles
OUT ?= $(BASE)/exp_00670/001_writer
SPEC=../tasks/00658-event-writer.json
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -Bu
.NOTPARALLEL:
.PHONY: all check fit audit
all: check fit audit
check fit audit:
	$(PY) -m event_memory.writer $@ "$(ROOTS)" "$(INPUT)" "$(OUT)" "$(SPEC)"
