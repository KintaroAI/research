BASE ?= $(HOME)/data/research/llm-fundamentals
WORK ?= $(BASE)/exp_00619/training
REF ?= $(BASE)/exp_00619/001_routing
OUT ?= $(BASE)/exp_00634/001_codes
SPEC=../tasks/00622-e5-codes.json
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -Bu
ARGS="$(WORK)" "$(REF)" "$(OUT)" "$(SPEC)"
.NOTPARALLEL:
.PHONY: all setup check verify fit score audit page
all: setup check fit score audit page
setup:
	$(PY) ../../memory-eval check
	$(PY) -m unittest e5_memory.test_codes
check:
	$(PY) -m e5_memory.codes_gate check $(ARGS)
verify:
	$(PY) -m e5_memory.codes_gate verify $(ARGS)
fit: verify
	$(PY) -m e5_memory.codes_fit $(ARGS)
score:
	$(PY) -m e5_memory.codes_score $(ARGS)
audit:
	$(PY) -m e5_memory.codes_audit $(ARGS)
page:
	$(PY) page.py "$(OUT)"
