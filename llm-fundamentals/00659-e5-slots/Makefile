BASE ?= $(HOME)/data/research/llm-fundamentals
CACHE ?= $(BASE)/exp_00612/vectors
FLAT ?= $(BASE)/exp_00612/001_flat/public/queries.jsonl
LINKS ?= $(BASE)/exp_00626/001_links
EXPAND ?= $(BASE)/exp_00645/001_expand
OUT ?= $(BASE)/exp_00659/001_slots
SOURCES ?= $(HOME)/data/research/memory-eval/sources
SPEC=../tasks/00647-e5-slots.json
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -B
ARGS="$(CACHE)" "$(FLAT)" "$(SOURCES)" "$(LINKS)" "$(EXPAND)" "$(OUT)" "$(SPEC)"
.NOTPARALLEL:
.PHONY: all setup check rank score audit
all: setup check rank score audit
setup:
	$(PY) ../../memory-eval check --sources "$(SOURCES)"
	$(PY) -m unittest e5_memory.test_slots
check:
	$(PY) -u -m e5_memory.slots_gate $(ARGS)
rank:
	$(PY) -u -m e5_memory.slots_rank $(ARGS)
score:
	$(PY) -u -m e5_memory.slots_score $(ARGS)
audit:
	$(PY) -u -m e5_memory.slots_audit $(ARGS)
