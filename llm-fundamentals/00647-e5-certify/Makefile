BASE ?= $(HOME)/data/research/llm-fundamentals
PRIOR ?= $(BASE)/exp_00627/001_reader
CODES ?= $(BASE)/exp_00635/001_rolecodes
BOOKS ?= $(BASE)/exp_00634/001_codes
INCOMING ?= $(BASE)/exp_00636/001_drift
MOMENTS ?= $(BASE)/exp_00637/001_moments
LEXICAL ?= $(BASE)/exp_00638/001_lexical
ALIASES ?= $(BASE)/exp_00641/001_vocab
PREVIOUS ?= $(BASE)/exp_00644/001_canonical
QWEN ?= /tmp/frozen590/Qwen2.5-3B-Instruct
OUT ?= $(BASE)/exp_00647/001_certify
SPEC=../tasks/00635-e5-certify.json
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
OLDARGS="$(PRIOR)" "$(CODES)" "$(BOOKS)" "$(INCOMING)" "$(MOMENTS)" "$(LEXICAL)" "$(QWEN)" "$(OUT)" "$(SPEC)"
ARGS="$(PRIOR)" "$(CODES)" "$(BOOKS)" "$(INCOMING)" "$(MOMENTS)" "$(LEXICAL)" "$(ALIASES)" "$(PREVIOUS)" "$(QWEN)" "$(OUT)" "$(SPEC)"
.NOTPARALLEL:
.PHONY: all setup check verify test audit
all: setup check test audit roles
setup:
	$(PY) ../../memory-eval check
	$(PY) -m unittest e5_memory.test_certify e5_memory.test_canonical e5_memory.test_vocab e5_memory.test_lexical e5_memory.test_drift_cases
check:
	$(PY) -m e5_memory.certify_gate check $(ARGS)
verify:
	$(PY) -m e5_memory.certify_gate verify $(ARGS)
test: verify
	$(PY) -m e5_memory.certify_write $(ARGS)
	$(PY) -m e5_memory.vocab_run $(OLDARGS)
audit:
	$(PY) -m e5_memory.certify_audit $(ARGS)
.PHONY: roles
roles:
	$(PY) -m e5_memory.certify_roles "$(PRIOR)" "$(INCOMING)" "$(QWEN)" "$(OUT)"
