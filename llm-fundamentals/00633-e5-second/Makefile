BASE ?= $(HOME)/data/research/llm-fundamentals
PRIOR ?= $(BASE)/exp_00624/002_disjoint
TRACE ?= $(BASE)/exp_00632/001_dual
OUT ?= $(BASE)/exp_00633/001_second
SPEC=../tasks/00621-e5-second.json
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -Bu
ARGS="$(PRIOR)" "$(TRACE)" "$(OUT)" "$(SPEC)"
.NOTPARALLEL:
.PHONY: all setup check verify run score audit
all: setup check run score audit
setup:
	$(PY) ../../memory-eval check
	$(PY) -m unittest e5_memory.test_second
check:
	$(PY) -m e5_memory.second_gate check $(ARGS)
verify:
	$(PY) -m e5_memory.second_gate verify $(ARGS)
run: verify
	$(PY) -m e5_memory.second_run $(ARGS)
score:
	$(PY) -m e5_memory.second_score $(ARGS)
audit:
	$(PY) -m e5_memory.second_audit $(ARGS)
