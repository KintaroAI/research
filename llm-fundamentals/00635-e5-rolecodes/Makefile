BASE ?= $(HOME)/data/research/llm-fundamentals
PRIOR ?= $(BASE)/exp_00627/001_reader
BOOKS ?= $(BASE)/exp_00634/001_codes
QWEN ?= /tmp/frozen590/Qwen2.5-3B-Instruct
OUT ?= $(BASE)/exp_00635/001_rolecodes
SPEC=../tasks/00623-e5-rolecodes.json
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
ARGS="$(PRIOR)" "$(BOOKS)" "$(QWEN)" "$(OUT)" "$(SPEC)"
.NOTPARALLEL:
.PHONY: all setup check verify run replay audit
all: setup check run replay audit
setup:
	$(PY) ../../memory-eval check
	$(PY) -m unittest e5_memory.test_codes e5_memory.test_read e5_memory.test_rolecodes_score
check:
	$(PY) -m e5_memory.rolecodes_gate check $(ARGS)
verify:
	$(PY) -m e5_memory.rolecodes_gate verify $(ARGS)
run: verify
	$(PY) -m e5_memory.rolecodes_run run $(ARGS)
replay:
	$(PY) -m e5_memory.rolecodes_run replay $(ARGS)
audit:
	$(PY) -m e5_memory.rolecodes_audit $(ARGS)
