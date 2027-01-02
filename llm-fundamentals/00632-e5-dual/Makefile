BASE ?= $(HOME)/data/research/llm-fundamentals
PRIOR ?= $(BASE)/exp_00624/002_disjoint
OUT ?= $(BASE)/exp_00632/001_dual
SPEC=../tasks/00620-e5-dual.json
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -Bu
ARGS="$(PRIOR)" "$(OUT)" "$(SPEC)"
.NOTPARALLEL:
.PHONY: all setup check verify run score audit page
all: setup check run score audit page
setup:
	$(PY) ../../memory-eval check
	$(PY) -m unittest e5_memory.test_dual
check:
	$(PY) -m e5_memory.dual_gate check $(ARGS)
verify:
	$(PY) -m e5_memory.dual_gate verify $(ARGS)
run: verify
	$(PY) -m e5_memory.dual_run $(ARGS)
score:
	$(PY) -m e5_memory.dual_score "$(PRIOR)" "$(OUT)"
audit:
	$(PY) -m e5_memory.dual_audit "$(PRIOR)" "$(OUT)"
page:
	$(PY) page.py "$(OUT)"
