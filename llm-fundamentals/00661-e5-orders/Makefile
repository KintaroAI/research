BASE ?= $(HOME)/data/research/llm-fundamentals
PRIOR ?= $(BASE)/exp_00624/002_disjoint
CAP ?= $(BASE)/exp_00639/001_cap
PLACE ?= $(BASE)/exp_00640/001_placement
DEFERRED ?= $(BASE)/exp_00652/001_deferred
QUANT ?= $(BASE)/exp_00658/001_quant
OUT ?= $(BASE)/exp_00661/001_orders
SPEC=../tasks/00649-e5-orders.json
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -Bu
ARGS="$(PRIOR)" "$(CAP)" "$(PLACE)" "$(DEFERRED)" "$(QUANT)" "$(OUT)" "$(SPEC)"
.NOTPARALLEL:
.PHONY: all setup check live replay score audit
all: setup check live replay score audit
setup:
	$(PY) ../../memory-eval check
	$(PY) -m unittest e5_memory.test_codes
check:
	$(PY) -m e5_memory.quant_order_gate $(ARGS)
live replay:
	$(PY) -m e5_memory.quant_orders $@ $(ARGS)
score:
	$(PY) -m e5_memory.quant_order_score $(ARGS)
audit:
	$(PY) -m e5_memory.quant_order_audit $(ARGS)
