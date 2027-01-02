BASE ?= $(HOME)/data/research/llm-fundamentals
PRIOR ?= $(BASE)/exp_00624/002_disjoint
OUT ?= $(BASE)/exp_00631/001_graph
ARCHIVE ?= $(BASE)/exp_00631/hnswlib-0.8.0.tar.gz
SPEC=../tasks/00619-e5-graph.json
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -Bu
ARGS="$(PRIOR)" "$(OUT)" "$(SPEC)" "$(ARCHIVE)"
.NOTPARALLEL:
.PHONY: all setup check verify run replay score audit page
all: setup check run replay score audit page
setup:
	$(PY) ../../memory-eval check
	$(PY) -m e5_memory.graph_build "$(OUT)" "$(ARCHIVE)"
	$(PY) -m unittest e5_memory.test_graph
check:
	$(PY) -m e5_memory.graph_gate check $(ARGS)
verify:
	$(PY) -m e5_memory.graph_gate verify $(ARGS)
run: verify
	$(PY) -m e5_memory.graph_run live $(ARGS)
replay:
	$(PY) -m e5_memory.graph_run replay $(ARGS)
score:
	$(PY) -m e5_memory.graph_score "$(PRIOR)" "$(OUT)"
audit:
	$(PY) -m e5_memory.graph_audit "$(PRIOR)" "$(OUT)"
page:
	$(PY) page.py "$(OUT)"
