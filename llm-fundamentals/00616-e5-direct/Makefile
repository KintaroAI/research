BASE ?= $(HOME)/data/research/llm-fundamentals
LONGFLAT ?= $(BASE)/exp_00612/001_flat
LONGPAIRS ?= $(BASE)/exp_00614/001_pairs
REF ?= $(BASE)/exp_00615/001_short
MODEL ?= $(BASE)/exp_00612/frozen_e5
SHORT ?= $(BASE)/exp_00615/vectors
TOP ?= $(BASE)/exp_00616/vectors
SOURCES ?= $(HOME)/data/research/memory-eval/sources
OUT ?= $(BASE)/exp_00616/001_direct
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=0
export E5_CACHE=$(SHORT)
export ABCD_CACHE=$(TOP)
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -B
EVAL=$(PY) ../../memory-eval
ARMS=--system ../dev/e5_memory/quad_time.py --system ../dev/e5_memory/quad_group.py
.NOTPARALLEL:
.PHONY: all setup prepare check score verify analyze windows page
all: setup prepare check score verify analyze windows page
setup:
	$(EVAL) check --sources "$(SOURCES)"
	$(PY) -m unittest e5_memory.test_quads e5_memory.test_pairs e5_memory.test_short
prepare:
	$(PY) -m e5_memory.quad_encode "$(SOURCES)" "$(MODEL)" "$(SHORT)" "$(REF)" "$(TOP)" "$(OUT)"
check:
	$(PY) -m e5_memory.quad_check "$(SOURCES)" "$(REF)" "$(OUT)" "$(MODEL)"
score:
	$(EVAL) run local --sizes 16,256,4096 $(ARMS) --out "$(OUT)/local"
	$(EVAL) run mqar --sizes 16,256,4096 $(ARMS) --reader ../dev/memory_eval/example.py --out "$(OUT)/copy"
	$(EVAL) run nolima-fixed --data "$(SOURCES)/nolima" $(ARMS) --out "$(OUT)/fixed"
	$(EVAL) run public --data "$(SOURCES)" $(ARMS) --out "$(OUT)/public"
verify:
	$(PY) -m e5_memory.verify_quads "$(OUT)" "$(SOURCES)" "$(SHORT)" "$(TOP)"
analyze:
	$(PY) analysis.py "$(OUT)" "$(REF)" "$(LONGFLAT)" "$(SOURCES)"
windows:
	$(PY) windows.py "$(OUT)" "$(REF)" "$(SOURCES)"
page:
	$(PY) page.py "$(LONGFLAT)" "$(LONGPAIRS)" "$(REF)" "$(OUT)"
