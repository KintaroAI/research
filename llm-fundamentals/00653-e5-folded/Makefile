BASE ?= $(HOME)/data/research/llm-fundamentals
PRIOR ?= $(BASE)/exp_00627/001_reader
INCOMING ?= $(BASE)/exp_00636/001_drift
ALIASES ?= $(BASE)/exp_00641/001_vocab
PREVIOUS ?= $(BASE)/exp_00644/001_canonical
CERT ?= $(BASE)/exp_00647/001_certify
IDENTITY ?= $(BASE)/exp_00651/001_identity
QWEN ?= /tmp/frozen590/Qwen2.5-3B-Instruct
OUT ?= $(BASE)/exp_00653/001_folded
SPEC=../tasks/00641-e5-folded.json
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
ARGS="$(PRIOR)" "$(INCOMING)" "$(CERT)" "$(IDENTITY)" "$(QWEN)" "$(OUT)" "$(SPEC)"
.NOTPARALLEL:
.PHONY: all setup check select test audit
all: setup check select test audit
setup:
	$(PY) ../../memory-eval check
	$(PY) -m unittest e5_memory.test_identity e5_memory.test_certify
check select:
	$(PY) -m e5_memory.folded_run $@ $(ARGS) "$(ALIASES)" "$(PREVIOUS)"
test:
	$(PY) -m e5_memory.folded_run test $(ARGS) "$(ALIASES)" "$(PREVIOUS)"
audit:
	$(PY) -m e5_memory.folded_audit $(ARGS)
