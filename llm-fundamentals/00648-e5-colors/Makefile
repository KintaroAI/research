BASE ?= $(HOME)/data/research/llm-fundamentals
QWEN ?= /tmp/frozen590/Qwen2.5-3B-Instruct
PRIOR ?= $(BASE)/exp_00627/001_reader
PREFIX ?= $(BASE)/exp_00630/001_prefix
TEACHER ?= $(BASE)/exp_00643/001_continue
RED ?= $(BASE)/exp_00646/001_acquire
OUT ?= $(BASE)/exp_00648/001_colors
SPEC=../tasks/00636-e5-colors.json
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
ARGS="$(QWEN)" "$(PRIOR)" "$(PREFIX)" "$(TEACHER)" "$(RED)" "$(OUT)" "$(SPEC)"
.NOTPARALLEL:
.PHONY: all setup check verify train replay audit page
all: setup check train replay audit page
setup:
	$(PY) ../../memory-eval check
	$(PY) -m unittest e5_memory.test_continue e5_memory.test_prefix e5_memory.test_acquire e5_memory.test_colors
check verify train replay:
	$(PY) -m e5_memory.colors $@ $(ARGS)
audit:
	$(PY) -m e5_memory.colors_audit $(ARGS)
page:
	$(PY) page.py "$(RED)" "$(OUT)"
