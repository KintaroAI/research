BASE ?= $(HOME)/data/research/llm-fundamentals
QWEN ?= /tmp/frozen590/Qwen2.5-3B-Instruct
E5 ?= /tmp/e5ref/model
MIXED ?= $(BASE)/exp_00656/001_mixed
OUT ?= $(BASE)/exp_00662/001_cues
SPEC=../tasks/00650-e5-cues.json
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
ARGS="$(QWEN)" "$(E5)" "$(MIXED)" "$(OUT)" "$(SPEC)"
.NOTPARALLEL:
.PHONY: all setup check rank score audit page
all: setup check rank score audit page
setup:
	$(PY) ../../memory-eval check
	$(PY) -m unittest e5_memory.cue_index
check rank:
	$(PY) -m e5_memory.cue_search $@ $(ARGS)
score:
	$(PY) -m e5_memory.cue_score $(ARGS)
audit:
	$(PY) -m e5_memory.cue_audit $(ARGS)
page:
	$(PY) -m e5_memory.cue_page "$(MIXED)" "$(OUT)" "$(OUT)/index.html"
