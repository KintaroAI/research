BASE ?= $(HOME)/data/research/llm-fundamentals
PRIOR ?= $(BASE)/exp_00624/002_disjoint
STOCK ?= $(BASE)/exp_00631/001_graph
CAP ?= $(BASE)/exp_00639/001_cap
DUAL ?= $(BASE)/exp_00632/001_dual
OUT ?= $(BASE)/exp_00640/001_placement
ARCHIVE ?= $(BASE)/exp_00631/hnswlib-0.8.0.tar.gz
SPEC=../tasks/00628-e5-placement.json
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -Bu
ARGS="$(PRIOR)" "$(STOCK)" "$(CAP)" "$(DUAL)" "$(OUT)" "$(SPEC)" "$(ARCHIVE)"
.NOTPARALLEL:
.PHONY: all setup check verify run replay score audit
all: setup check run replay score audit
setup:
	$(PY) ../../memory-eval check
	$(PY) -m e5_memory.cap_build "$(OUT)" "$(ARCHIVE)"
	$(PY) -m e5_memory.cap_probe "$(OUT)" "$(STOCK)"
check:
	$(PY) -m e5_memory.place_gate check $(ARGS)
verify:
	$(PY) -m e5_memory.place_gate verify $(ARGS)
run: verify
	$(PY) -m e5_memory.place_run live $(ARGS)
replay:
	$(PY) -m e5_memory.place_run replay $(ARGS)
score:
	$(PY) -m e5_memory.place_score $(ARGS)
audit:
	$(PY) -m e5_memory.place_audit $(ARGS)
	$(PY) page.py "$(OUT)"
