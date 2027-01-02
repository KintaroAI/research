BASE ?= $(HOME)/data/research/llm-fundamentals
INPUT ?= $(BASE)
OUT ?= $(BASE)/exp_00668/001_roles
SPEC=../tasks/00656-event-roles.json
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -Bu
.NOTPARALLEL:
.PHONY: all check cache fit audit
all: check cache fit audit
check cache fit audit:
	$(PY) -m event_memory.roles $@ "$(INPUT)" "$(OUT)" "$(SPEC)"
	$(if $(filter audit,$@),$(PY) -m event_memory.integrity "$(OUT)")
