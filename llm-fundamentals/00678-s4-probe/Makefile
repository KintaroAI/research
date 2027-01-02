BASE ?= $(HOME)/data/research/llm-fundamentals
INPUT ?= $(BASE)
OUT ?= $(BASE)/exp_00678/001_probe
SPEC=../tasks/00666-s4-probe.json
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -Bu
.NOTPARALLEL:
.PHONY: all check fit audit
all: check fit audit
check fit audit:
	$(PY) -m expansion.probe $@ "$(INPUT)" "$(OUT)" "$(SPEC)"
