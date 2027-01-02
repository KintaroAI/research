BASE ?= $(HOME)/data/research/llm-fundamentals
PRIOR ?= $(BASE)/exp_00627/001_reader
CODES ?= $(BASE)/exp_00635/001_rolecodes
BOOKS ?= $(BASE)/exp_00634/001_codes
INCOMING ?= $(BASE)/exp_00636/001_drift
MOMENTS ?= $(BASE)/exp_00637/001_moments
QWEN ?= /tmp/frozen590/Qwen2.5-3B-Instruct
OUT ?= $(BASE)/exp_00638/001_lexical
SPEC=../tasks/00626-e5-lexical.json
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -Bu
ARGS="$(PRIOR)" "$(CODES)" "$(BOOKS)" "$(INCOMING)" "$(MOMENTS)" "$(QWEN)" "$(OUT)" "$(SPEC)"
.NOTPARALLEL:
.PHONY: all setup check verify test audit
all: setup check test audit
setup:
	$(PY) ../../memory-eval check
	$(PY) -m unittest e5_memory.test_lexical e5_memory.test_drift_cases
check:
	$(PY) -m e5_memory.lexical_gate check $(ARGS)
verify:
	$(PY) -m e5_memory.lexical_gate verify $(ARGS)
test: verify
	$(PY) -m e5_memory.lexical_run $(ARGS)
audit:
	$(PY) -m e5_memory.lexical_audit $(ARGS)
