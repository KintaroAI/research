BASE ?= $(HOME)/data/research/llm-fundamentals
PRIOR ?= $(BASE)/exp_00627/001_reader
CODES ?= $(BASE)/exp_00635/001_rolecodes
BOOKS ?= $(BASE)/exp_00634/001_codes
INCOMING ?= $(BASE)/exp_00636/001_drift
QWEN ?= /tmp/frozen590/Qwen2.5-3B-Instruct
OUT ?= $(BASE)/exp_00637/001_moments
SPEC=../tasks/00625-e5-moments.json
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
ARGS="$(PRIOR)" "$(CODES)" "$(BOOKS)" "$(INCOMING)" "$(QWEN)" "$(OUT)" "$(SPEC)"
.NOTPARALLEL:
.PHONY: all setup check verify fit test audit
all: setup check fit test audit
setup:
	$(PY) ../../memory-eval check
	$(PY) -m unittest e5_memory.test_moments e5_memory.test_drift_cases
check:
	$(PY) -m e5_memory.moments_gate check $(ARGS)
verify:
	$(PY) -m e5_memory.moments_gate verify $(ARGS)
fit: verify
	$(PY) -m e5_memory.moments "$(PRIOR)" "$(INCOMING)" "$(OUT)" "$(SPEC)"
test: verify
	$(PY) -m e5_memory.moments_run $(ARGS)
audit:
	$(PY) -m e5_memory.moments_audit $(ARGS)
