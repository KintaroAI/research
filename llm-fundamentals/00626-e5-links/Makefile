BASE ?= $(HOME)/data/research/llm-fundamentals
CACHE ?= $(BASE)/exp_00612/vectors
FLAT ?= $(BASE)/exp_00612/001_flat/public/queries.jsonl
OUT ?= $(BASE)/exp_00626/001_links
SOURCES ?= $(HOME)/data/research/memory-eval/sources
SPEC=../tasks/00614-e5-links.json
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -B
ARGS="$(CACHE)" "$(FLAT)" "$(SOURCES)" "$(OUT)" "$(SPEC)"
.NOTPARALLEL:
.PHONY: all setup check verify rank score audit page
all: setup check rank score audit page
setup:
	$(PY) ../../memory-eval check --sources "$(SOURCES)"
	$(PY) -m unittest e5_memory.test_links
check:
	$(PY) -m e5_memory.links_gate check $(ARGS)
verify:
	$(PY) -m e5_memory.links_gate verify $(ARGS)
rank: verify
	$(PY) -m e5_memory.links_rank $(ARGS)
score:
	$(PY) -m e5_memory.links_score $(ARGS)
audit:
	$(PY) -m e5_memory.links_audit $(ARGS)
page:
	$(PY) page.py "$(SOURCES)" "$(OUT)"
