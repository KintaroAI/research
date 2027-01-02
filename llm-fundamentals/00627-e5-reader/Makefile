BASE ?= $(HOME)/data/research/llm-fundamentals
E5 ?= /tmp/e5ref/model
QWEN ?= /tmp/frozen590/Qwen2.5-3B-Instruct
OUT ?= $(BASE)/exp_00627/001_reader
SPEC=../tasks/00615-e5-reader.json
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -Bu
ARGS="$(E5)" "$(QWEN)" "$(OUT)" "$(SPEC)"
.NOTPARALLEL:
.PHONY: all setup check verify train evaluate replay audit
all: setup check train evaluate replay audit
setup:
	$(PY) ../../memory-eval check
	$(PY) -m unittest e5_memory.test_read
check:
	$(PY) -m e5_memory.read_gate check $(ARGS)
verify:
	$(PY) -m e5_memory.read_gate verify $(ARGS)
train: verify
	$(PY) -m e5_memory.read_fit $(ARGS)
evaluate: verify
	$(PY) -m e5_memory.read_eval run $(ARGS)
replay:
	$(PY) -m e5_memory.read_eval replay $(ARGS)
audit:
	$(PY) -m e5_memory.read_audit "$(OUT)" "$(SPEC)"
