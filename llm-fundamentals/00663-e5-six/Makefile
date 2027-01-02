BASE ?= $(HOME)/data/research/llm-fundamentals
PRIOR ?= $(BASE)/exp_00624/002_disjoint
CAP ?= $(BASE)/exp_00639/001_cap
PLACE ?= $(BASE)/exp_00640/001_placement
DEFERRED ?= $(BASE)/exp_00652/001_deferred
QUANT ?= $(BASE)/exp_00658/001_quant
ORDERS ?= $(BASE)/exp_00661/001_orders
OUT ?= $(BASE)/exp_00663/001_six
SPEC=../tasks/00651-e5-six.json
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -Bu
ARGS="$(PRIOR)" "$(CAP)" "$(PLACE)" "$(DEFERRED)" "$(QUANT)" "$(ORDERS)" "$(OUT)" "$(SPEC)"
.NOTPARALLEL:
.PHONY: all setup check live replay score audit page
all: setup check live replay score audit page
setup:
	$(PY) ../../memory-eval check
	$(PY) -m unittest e5_memory.test_codes
check:
	$(PY) -m e5_memory.six_gate $(ARGS)
live replay:
	$(PY) -m e5_memory.six_orders $@ $(ARGS)
score:
	$(PY) -m e5_memory.six_score $(ARGS)
audit:
	$(PY) -m e5_memory.six_audit $(ARGS)
page:
	$(PY) -m e5_memory.graph_page "$(ORDERS)" "$(OUT)" "$(OUT)/index.html"
