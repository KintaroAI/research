BASE ?= $(HOME)/data/research/llm-fundamentals
PRIOR ?= $(BASE)/exp_00627/001_reader
CODES ?= $(BASE)/exp_00635/001_rolecodes
BOOKS ?= $(BASE)/exp_00634/001_codes
INCOMING ?= $(BASE)/exp_00636/001_drift
MOMENTS ?= $(BASE)/exp_00637/001_moments
LEXICAL ?= $(BASE)/exp_00638/001_lexical
QWEN ?= /tmp/frozen590/Qwen2.5-3B-Instruct
OUT ?= $(BASE)/exp_00641/001_vocab
SPEC=../tasks/00629-e5-vocab.json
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
ARGS="$(PRIOR)" "$(CODES)" "$(BOOKS)" "$(INCOMING)" "$(MOMENTS)" "$(LEXICAL)" "$(QWEN)" "$(OUT)" "$(SPEC)"
.NOTPARALLEL:
.PHONY: all setup check verify test audit
all: setup check test audit
setup:
	$(PY) ../../memory-eval check
	$(PY) -m unittest e5_memory.test_vocab e5_memory.test_lexical e5_memory.test_drift_cases
check:
	$(PY) -m e5_memory.vocab_gate check $(ARGS)
verify:
	$(PY) -m e5_memory.vocab_gate verify $(ARGS)
test: verify
	$(PY) -m e5_memory.vocab_write $(ARGS)
	$(PY) -m e5_memory.vocab_run $(ARGS)
audit:
	$(PY) -m e5_memory.vocab_audit $(ARGS)
.PHONY: diagnose
diagnose:
	$(PY) -m e5_memory.vocab_ambiguity $(ARGS)
