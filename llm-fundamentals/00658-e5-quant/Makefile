BASE ?= $(HOME)/data/research/llm-fundamentals
PRIOR ?= $(BASE)/exp_00624/002_disjoint
STOCK ?= $(BASE)/exp_00631/001_graph
CAP ?= $(BASE)/exp_00639/001_cap
DEFERRED ?= $(BASE)/exp_00652/001_deferred
CODES ?= $(BASE)/exp_00634/001_codes
WORK ?= $(BASE)/exp_00619/training
REF ?= $(BASE)/exp_00619/001_routing
OUT ?= $(BASE)/exp_00658/001_quant
ARCHIVE ?= $(BASE)/exp_00631/hnswlib-0.8.0.tar.gz
SPEC=../tasks/00646-e5-quant.json
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -Bu
ARGS="$(PRIOR)" "$(CAP)" "$(DEFERRED)" "$(OUT)" "$(SPEC)"
.NOTPARALLEL:
.PHONY: all setup check run replay pack score audit
all: setup check run replay pack score audit
setup:
	$(PY) ../../memory-eval check
	$(PY) -m unittest e5_memory.test_codes
	$(PY) -m e5_memory.deferred_build "$(OUT)" "$(ARCHIVE)"
	$(PY) -m e5_memory.cap_probe "$(OUT)" "$(STOCK)"
check:
	$(PY) -m e5_memory.quant_gate $(ARGS) "$(STOCK)" "$(WORK)" "$(REF)" "$(CODES)"
run:
	$(PY) -m e5_memory.quant_walk live $(ARGS)
replay:
	$(PY) -m e5_memory.quant_walk replay $(ARGS)
pack:
	$(PY) -m e5_memory.packed_walk "$(OUT)"
score:
	$(PY) -m e5_memory.quant_score $(ARGS)
audit:
	$(PY) -m e5_memory.quant_audit $(ARGS)
