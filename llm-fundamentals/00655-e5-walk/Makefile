BASE ?= $(HOME)/data/research/llm-fundamentals
PRIOR ?= $(BASE)/exp_00624/002_disjoint
STOCK ?= $(BASE)/exp_00631/001_graph
CAP ?= $(BASE)/exp_00639/001_cap
EDGE ?= $(BASE)/exp_00642/001_edge
DEFERRED ?= $(BASE)/exp_00652/001_deferred
OUT ?= $(BASE)/exp_00655/001_walk
ARCHIVE ?= $(BASE)/exp_00631/hnswlib-0.8.0.tar.gz
SPEC=../tasks/00643-e5-walk.json
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -Bu
ARGS="$(PRIOR)" "$(CAP)" "$(EDGE)" "$(DEFERRED)" "$(OUT)" "$(SPEC)"
.NOTPARALLEL:
.PHONY: all setup check run replay score audit
all: setup check run replay score audit
setup:
	$(PY) ../../memory-eval check
	$(PY) -m e5_memory.deferred_build "$(OUT)" "$(ARCHIVE)"
	$(PY) -m e5_memory.cap_probe "$(OUT)" "$(STOCK)"
check:
	$(PY) -m e5_memory.walk_gate $(ARGS) "$(STOCK)"
run:
	$(PY) -m e5_memory.growth_walk live $(ARGS)
replay:
	$(PY) -m e5_memory.growth_walk replay $(ARGS)
score:
	$(PY) -m e5_memory.walk_score $(ARGS)
audit:
	$(PY) -m e5_memory.walk_audit $(ARGS)
