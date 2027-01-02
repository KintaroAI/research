BASE ?= $(HOME)/data/research/llm-fundamentals
QWEN ?= /tmp/frozen590/Qwen2.5-3B-Instruct
PRIOR ?= $(BASE)/exp_00627/001_reader
PREV ?= $(BASE)/exp_00628/001_bridge
OUT ?= $(BASE)/exp_00629/001_explicit
SPEC=../tasks/00617-e5-explicit.json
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
ARGS="$(QWEN)" "$(PRIOR)" "$(PREV)" "$(OUT)" "$(SPEC)"
.NOTPARALLEL:
.PHONY: all setup check verify run replay audit
all: setup check run replay audit page
setup:
	$(PY) ../../memory-eval check
	$(PY) -m unittest e5_memory.test_read e5_memory.test_bridge e5_memory.test_explicit
check:
	$(PY) -m e5_memory.explicit_run check $(ARGS)
verify:
	$(PY) -m e5_memory.explicit_run verify $(ARGS)
run: verify
	$(PY) -m e5_memory.explicit_run run $(ARGS)
replay:
	$(PY) -m e5_memory.explicit_run replay $(ARGS)
audit:
	$(PY) -m e5_memory.explicit_audit "$(PRIOR)" "$(PREV)" "$(OUT)" "$(SPEC)"
.PHONY: page
page:
	$(PY) page.py "$(PRIOR)" "$(PREV)" "$(OUT)"
