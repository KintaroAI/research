BASE ?= $(HOME)/data/research/llm-fundamentals
PRIOR ?= $(BASE)/exp_00627/001_reader
BOOKS ?= $(BASE)/exp_00634/001_codes
CODES ?= $(BASE)/exp_00635/001_rolecodes
INCOMING ?= $(BASE)/exp_00636/001_drift
MOMENTS ?= $(BASE)/exp_00637/001_moments
LEXICAL ?= $(BASE)/exp_00638/001_lexical
CERT ?= $(BASE)/exp_00647/001_certify
ORACLE ?= $(BASE)/exp_00650/001_actors
QWEN ?= /tmp/frozen590/Qwen2.5-3B-Instruct
OUT ?= $(BASE)/exp_00651/001_identity
SPEC=../tasks/00639-e5-identity.json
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
ARGS="$(PRIOR)" "$(INCOMING)" "$(CERT)" "$(QWEN)" "$(OUT)" "$(SPEC)"
.NOTPARALLEL:
.PHONY: all setup prepare check verify fit select test audit page
all: setup prepare check fit select test audit page
setup:
	$(PY) ../../memory-eval check
	$(PY) -m unittest e5_memory.test_actors e5_memory.test_identity
prepare:
	$(PY) -m e5_memory.identity_fit prepare "$(PRIOR)" "$(MOMENTS)" "$(OUT)"
check:
	$(PY) -m e5_memory.identity_gate $(ARGS) "$(MOMENTS)" "$(LEXICAL)" "$(CODES)" "$(BOOKS)" "$(ORACLE)"
verify:
	$(PY) -c 'from pathlib import Path; from e5_memory.campaign import verify; verify(Path("$(OUT)"),Path("$(SPEC)"))'
fit:
	$(PY) -m e5_memory.identity_fit fit "$(PRIOR)" "$(INCOMING)" "$(OUT)" "$(SPEC)"
select:
	$(PY) -m e5_memory.identity_select $(ARGS)
test:
	$(PY) -m e5_memory.identity_run $(ARGS)
audit:
	$(PY) -m e5_memory.identity_audit $(ARGS)
page:
	$(PY) page.py "$(ORACLE)" "$(OUT)" --qwen "$(QWEN)"
