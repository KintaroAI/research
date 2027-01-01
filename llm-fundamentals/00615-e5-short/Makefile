BASE ?= $(HOME)/data/research/llm-fundamentals
LONGFLAT ?= $(BASE)/exp_00612/001_flat
LONGPAIRS ?= $(BASE)/exp_00614/001_pairs
LONGCACHE ?= $(BASE)/exp_00612/vectors
MODEL ?= $(BASE)/exp_00612/frozen_e5
CACHE ?= $(BASE)/exp_00615/vectors
SOURCES ?= $(HOME)/data/research/memory-eval/sources
OUT ?= $(BASE)/exp_00615/001_short
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=2
export RAYON_NUM_THREADS=12
export CUDA_VISIBLE_DEVICES=0
export E5_CACHE=$(CACHE)
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -B
EVAL=$(PY) ../../memory-eval
ARMS_scan=--system ../dev/e5_memory/flat.py
ARMS_pairs=--system ../dev/e5_memory/pair_time.py --system ../dev/e5_memory/pair_group.py
.NOTPARALLEL:
.PHONY: all setup prepare check scan pairs verify analyze page
all: setup prepare check scan pairs verify analyze page
setup:
	$(EVAL) check --sources "$(SOURCES)"
	$(PY) -m unittest e5_memory.test_short e5_memory.test_pairs e5_memory.test_flat
prepare:
	$(PY) -m e5_memory.short_encode "$(SOURCES)" "$(MODEL)" "$(LONGCACHE)" "$(LONGFLAT)" "$(CACHE)" "$(OUT)"
check:
	$(PY) -m e5_memory.short_check "$(SOURCES)" "$(LONGCACHE)" "$(OUT)"
scan pairs:
	$(EVAL) run local --sizes 16,256,4096 $(ARMS_$@) --out "$(OUT)/$@/local"
	$(EVAL) run mqar --sizes 16,256,4096 $(ARMS_$@) --reader ../dev/memory_eval/example.py --out "$(OUT)/$@/copy"
	$(EVAL) run nolima-fixed --data "$(SOURCES)/nolima" $(ARMS_$@) --out "$(OUT)/$@/fixed"
	$(EVAL) run public --data "$(SOURCES)" $(ARMS_$@) --out "$(OUT)/$@/public"
verify:
	$(PY) -m e5_memory.short_check "$(SOURCES)" "$(LONGCACHE)" "$(OUT)" --replay
analyze:
	$(PY) analysis.py "$(OUT)" "$(LONGFLAT)" "$(LONGPAIRS)" "$(SOURCES)"
	$(PY) exposure.py "$(LONGCACHE)" "$(SOURCES)" "$(OUT)" "$(LONGFLAT)" "$(LONGPAIRS)"
page:
	$(PY) page.py "$(LONGFLAT)" "$(LONGPAIRS)" "$(OUT)"
