BASE ?= $(HOME)/data/research/llm-fundamentals
CACHE ?= $(BASE)/exp_00612/vectors
FLAT ?= $(BASE)/exp_00612/001_flat/public/queries.jsonl
LINKS ?= $(BASE)/exp_00626/001_links
OUT ?= $(BASE)/exp_00645/001_expand
SOURCES ?= $(HOME)/data/research/memory-eval/sources
SPEC=../tasks/00633-e5-expand.json
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -B
ARGS="$(CACHE)" "$(FLAT)" "$(SOURCES)" "$(LINKS)" "$(OUT)" "$(SPEC)"
.NOTPARALLEL:
.PHONY: all setup check verify rank score audit
all: setup check rank score audit repeated page
setup:
	$(PY) ../../memory-eval check --sources "$(SOURCES)"
	$(PY) -m unittest e5_memory.test_links e5_memory.test_expand
check:
	$(PY) -m e5_memory.expand_gate check $(ARGS)
verify:
	$(PY) -m e5_memory.expand_gate verify $(ARGS)
rank: verify
	$(PY) -m e5_memory.expand_rank $(ARGS)
score:
	$(PY) -m e5_memory.expand_score $(ARGS)
audit:
	$(PY) -m e5_memory.expand_audit $(ARGS)
.PHONY: repeated
repeated:
	$(PY) -m e5_memory.expand_repeat $(ARGS)
.PHONY: page
page:
	$(PY) page.py "$(SOURCES)" "$(OUT)"
