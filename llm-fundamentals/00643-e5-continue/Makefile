BASE ?= $(HOME)/data/research/llm-fundamentals
QWEN ?= /tmp/frozen590/Qwen2.5-3B-Instruct
PRIOR ?= $(BASE)/exp_00627/001_reader
PREFIX ?= $(BASE)/exp_00630/001_prefix
OUT ?= $(BASE)/exp_00643/001_continue
SPEC=../tasks/00631-e5-continue.json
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
ARGS="$(QWEN)" "$(PRIOR)" "$(PREFIX)" "$(OUT)" "$(SPEC)"
.NOTPARALLEL:
.PHONY: all setup check verify train run replay audit
all: setup check train run replay audit
setup:
	$(PY) ../../memory-eval check
	$(PY) -m unittest e5_memory.test_read e5_memory.test_prefix e5_memory.test_continue
check:
	$(PY) -m e5_memory.continue_gate check $(ARGS)
verify:
	$(PY) -m e5_memory.continue_gate verify $(ARGS)
train: verify
	$(PY) -m e5_memory.continue_fit $(ARGS)
run: verify
	$(PY) -m e5_memory.continue_run run $(ARGS)
replay:
	$(PY) -m e5_memory.continue_run replay $(ARGS)
audit:
	$(PY) -m e5_memory.continue_audit $(ARGS)
.PHONY: stride
stride:
	$(PY) -m e5_memory.continue_stride "$(QWEN)" "$(PRIOR)" "$(OUT)"
