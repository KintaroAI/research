BASE ?= $(HOME)/data/research/llm-fundamentals
INPUT ?= $(BASE)
OUT ?= $(BASE)/exp_00679/001_objectives
SPEC=../tasks/00667-s4-objectives.json
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -Bu
.NOTPARALLEL:
.PHONY: all check fit audit
all: check fit audit
check fit audit:
	$(PY) -m expansion.objectives $@ "$(INPUT)" "$(OUT)" "$(SPEC)"
