BASE ?= $(HOME)/data/research/llm-fundamentals
QWEN ?= /tmp/frozen590/Qwen2.5-3B-Instruct
PRIOR ?= $(BASE)/exp_00627/001_reader
PREFIX ?= $(BASE)/exp_00630/001_prefix
TEACHER ?= $(BASE)/exp_00643/001_continue
RED ?= $(BASE)/exp_00646/001_acquire
VARIED ?= $(BASE)/exp_00648/001_colors
PERSIST ?= $(BASE)/exp_00654/001_persist
E5 ?= /tmp/e5ref/model
OUT ?= $(BASE)/exp_00660/001_held
SPEC=../tasks/00648-e5-held.json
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
ARGS="$(QWEN)" "$(E5)" "$(PRIOR)" "$(PREFIX)" "$(TEACHER)" "$(RED)" "$(VARIED)" "$(PERSIST)" "$(OUT)" "$(SPEC)"
.NOTPARALLEL:
.PHONY: all setup bank check test audit
all: setup bank check test audit
setup:
	$(PY) ../../memory-eval check
	$(PY) -m unittest e5_memory.test_continue e5_memory.test_prefix e5_memory.test_acquire e5_memory.test_colors e5_memory.held_pairs
bank:
	$(PY) -m e5_memory.held_bank $(ARGS)
check test:
	$(PY) -m e5_memory.held_run $@ $(ARGS)
audit:
	$(PY) -m e5_memory.held_audit $(ARGS)
