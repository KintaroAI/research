BASE ?= $(HOME)/data/research/llm-fundamentals
QWEN ?= /tmp/frozen590/Qwen2.5-3B-Instruct
PRIOR ?= $(BASE)/exp_00627/001_reader
OUT ?= $(BASE)/exp_00628/001_bridge
SPEC=../tasks/00616-e5-bridge.json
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
ARGS="$(QWEN)" "$(PRIOR)" "$(OUT)" "$(SPEC)"
.NOTPARALLEL:
.PHONY: all setup check verify run replay audit
all: setup check run replay audit
setup:
	$(PY) ../../memory-eval check
	$(PY) -m unittest e5_memory.test_read e5_memory.test_bridge
check:
	$(PY) -m e5_memory.bridge_run check $(ARGS)
verify:
	$(PY) -m e5_memory.bridge_run verify $(ARGS)
run: verify
	$(PY) -m e5_memory.bridge_run run $(ARGS)
replay:
	$(PY) -m e5_memory.bridge_run replay $(ARGS)
audit:
	$(PY) -m e5_memory.bridge_audit "$(PRIOR)" "$(OUT)" "$(SPEC)"
.PHONY: stopped
stopped: audit
	$(PY) -m e5_memory.bridge_stop "$(PRIOR)" "$(OUT)" "$(SPEC)"
