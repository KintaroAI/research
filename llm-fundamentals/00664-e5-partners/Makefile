BASE ?= $(HOME)/data/research/llm-fundamentals
QWEN ?= /tmp/frozen590/Qwen2.5-3B-Instruct
PRIOR ?= $(BASE)/exp_00627/001_reader
PREFIX ?= $(BASE)/exp_00630/001_prefix
TEACHER ?= $(BASE)/exp_00643/001_continue
VARIED ?= $(BASE)/exp_00648/001_colors
HELD ?= $(BASE)/exp_00660/001_held
OUT ?= $(BASE)/exp_00664/001_partners
SPEC=../tasks/00652-e5-partners.json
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
ARGS="$(QWEN)" "$(PRIOR)" "$(PREFIX)" "$(TEACHER)" "$(VARIED)" "$(HELD)" "$(OUT)" "$(SPEC)"
.NOTPARALLEL:
.PHONY: all setup check train replay audit
all: setup check train replay audit
setup:
	$(PY) ../../memory-eval check
	$(PY) -m unittest e5_memory.test_continue e5_memory.test_prefix e5_memory.test_acquire e5_memory.test_colors e5_memory.held_pairs
check train replay:
	$(PY) -m e5_memory.partner_fit $@ $(ARGS)
audit:
	$(PY) -m e5_memory.partner_audit $(ARGS)
	$(PY) -m e5_memory.partner_verify "$(HELD)" "$(OUT)"
