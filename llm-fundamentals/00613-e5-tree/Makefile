BASE ?= $(HOME)/data/research/llm-fundamentals
REF ?= $(BASE)/exp_00611/001_reference
FLAT ?= $(BASE)/exp_00612/001_flat
CACHE ?= $(BASE)/exp_00612/vectors
SOURCES ?= $(HOME)/data/research/memory-eval/sources
OUT ?= $(BASE)/exp_00613/001_tree
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=2
export E5_CACHE=$(CACHE)
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -B
EVAL=$(PY) ../../memory-eval
ARMS=--system ../dev/e5_memory/group.py --system ../dev/e5_memory/time_tree.py

.NOTPARALLEL:
.PHONY: all check score verify overlap timing page
all: check score verify overlap timing page
check:
	$(PY) -m unittest e5_memory.test_tree
	$(EVAL) check --sources "$(SOURCES)"
	$(PY) -m e5_memory.tree_audit check "$(FLAT)" "$(SOURCES)"
score:
	$(EVAL) run local --sizes 16,256,4096 $(ARMS) --out "$(OUT)/local"
	$(EVAL) run mqar --sizes 16,256,4096 $(ARMS) --reader ../dev/memory_eval/example.py --out "$(OUT)/copy"
	$(EVAL) run public --data "$(SOURCES)" $(ARMS) --out "$(OUT)/public"
	$(EVAL) run nolima-fixed --data "$(SOURCES)/nolima" $(ARMS) --out "$(OUT)/fixed"
verify:
	$(PY) -m e5_memory.verify_tree "$(OUT)" "$(SOURCES)" "$(CACHE)"
	$(PY) -m e5_memory.tree_audit "$(OUT)" "$(FLAT)" "$(SOURCES)"
overlap:
	$(PY) overlap.py "$(FLAT)" "$(OUT)"
timing:
	$(PY) -m e5_memory.tree_timing "$(OUT)"
page:
	$(PY) page.py "$(REF)" "$(FLAT)" "$(OUT)"
