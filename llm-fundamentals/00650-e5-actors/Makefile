BASE ?= $(HOME)/data/research/llm-fundamentals
PRIOR ?= $(BASE)/exp_00627/001_reader
INCOMING ?= $(BASE)/exp_00636/001_drift
CERT ?= $(BASE)/exp_00647/001_certify
QWEN ?= /tmp/frozen590/Qwen2.5-3B-Instruct
OUT ?= $(BASE)/exp_00650/001_actors
SPEC=../tasks/00638-e5-actors.json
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
ARGS="$(PRIOR)" "$(INCOMING)" "$(CERT)" "$(QWEN)" "$(OUT)" "$(SPEC)"
.NOTPARALLEL:
.PHONY: all setup check verify run audit
all: setup check run audit
setup:
	$(PY) ../../memory-eval check
	$(PY) -m unittest e5_memory.test_actors
check verify run:
	$(PY) -m e5_memory.actors_run $@ $(ARGS)
audit:
	$(PY) -m e5_memory.actors_audit $(ARGS)
	$(PY) verify_choices.py "$(OUT)"
