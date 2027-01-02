BASE ?= $(HOME)/data/research/llm-fundamentals
PRIOR ?= $(BASE)/exp_00624/002_disjoint
STOCK ?= $(BASE)/exp_00631/001_graph
CAP ?= $(BASE)/exp_00639/001_cap
DUAL ?= $(BASE)/exp_00632/001_dual
PLACE ?= $(BASE)/exp_00640/001_placement
EDGE ?= $(BASE)/exp_00642/001_edge
PENDING ?= $(BASE)/exp_00649/001_pending
OUT ?= $(BASE)/exp_00652/001_deferred
ARCHIVE ?= $(BASE)/exp_00631/hnswlib-0.8.0.tar.gz
SPEC=../tasks/00640-e5-deferred.json
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -Bu
ARGS="$(PRIOR)" "$(STOCK)" "$(CAP)" "$(DUAL)" "$(PLACE)" "$(EDGE)" "$(PENDING)" "$(OUT)" "$(SPEC)" "$(ARCHIVE)"
.NOTPARALLEL:
.PHONY: all setup check verify run replay score audit
all: setup check run replay score audit
setup:
	$(PY) ../../memory-eval check
	$(PY) -m e5_memory.deferred_build "$(OUT)" "$(ARCHIVE)"
	$(PY) -m e5_memory.cap_probe "$(OUT)" "$(STOCK)"
check:
	$(PY) -m e5_memory.deferred_gate check $(ARGS)
verify:
	$(PY) -m e5_memory.deferred_gate verify $(ARGS)
run: verify
	$(PY) -m e5_memory.deferred_run live $(ARGS)
replay:
	$(PY) -m e5_memory.deferred_run replay $(ARGS)
score:
	$(PY) -m e5_memory.deferred_score $(ARGS)
audit:
	$(PY) -m e5_memory.deferred_audit $(ARGS)
