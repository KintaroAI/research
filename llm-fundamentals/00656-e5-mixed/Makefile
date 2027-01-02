BASE ?= $(HOME)/data/research/llm-fundamentals
PRIOR ?= $(BASE)/exp_00627/001_reader
INCOMING ?= $(BASE)/exp_00636/001_drift
MOMENTS ?= $(BASE)/exp_00637/001_moments
CERT ?= $(BASE)/exp_00647/001_certify
IDENTITY ?= $(BASE)/exp_00651/001_identity
FOLDED ?= $(BASE)/exp_00653/001_folded
E5 ?= /tmp/e5ref/model
QWEN ?= /tmp/frozen590/Qwen2.5-3B-Instruct
OUT ?= $(BASE)/exp_00656/001_mixed
SPEC=../tasks/00644-e5-mixed.json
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
ARGS="$(PRIOR)" "$(INCOMING)" "$(MOMENTS)" "$(CERT)" "$(IDENTITY)" "$(FOLDED)" "$(QWEN)" "$(E5)" "$(OUT)" "$(SPEC)"
.NOTPARALLEL:
.PHONY: all setup bank check test audit page
all: setup bank check test audit page
setup:
	$(PY) ../../memory-eval check
	$(PY) -m unittest e5_memory.test_identity e5_memory.test_certify
bank:
	$(PY) -m e5_memory.mixed_bank $(ARGS)
check test:
	$(PY) -m e5_memory.mixed_run $@ $(ARGS)
audit:
	$(PY) -m e5_memory.mixed_audit $(ARGS)
page:
	$(PY) page.py "$(OUT)" "$(QWEN)"
