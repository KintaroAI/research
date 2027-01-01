BASE ?= $(HOME)/data/research/llm-fundamentals
FLAT ?= $(BASE)/exp_00612/001_flat
DEEP ?= $(BASE)/exp_00613/001_tree
CACHE ?= $(BASE)/exp_00612/vectors
SOURCES ?= $(HOME)/data/research/memory-eval/sources
OUT ?= $(BASE)/exp_00614/001_pairs
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=2
export E5_CACHE=$(CACHE)
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -B
EVAL=$(PY) ../../memory-eval
ARMS=--system ../dev/e5_memory/pair_time.py --system ../dev/e5_memory/pair_group.py

.NOTPARALLEL:
.PHONY: all check score verify diagnostics page
all: check score verify diagnostics page
check:
	$(PY) -m unittest e5_memory.test_pairs
	$(EVAL) check --sources "$(SOURCES)"
	$(PY) -m e5_memory.pair_audit check "$(FLAT)" "$(DEEP)" "$(SOURCES)"
score:
	$(EVAL) run local --sizes 16,256,4096 $(ARMS) --out "$(OUT)/local"
	$(EVAL) run mqar --sizes 16,256,4096 $(ARMS) --reader ../dev/memory_eval/example.py --out "$(OUT)/copy"
	$(EVAL) run nolima-fixed --data "$(SOURCES)/nolima" $(ARMS) --out "$(OUT)/fixed"
	$(EVAL) run public --data "$(SOURCES)" $(ARMS) --out "$(OUT)/public"
verify:
	$(PY) -m e5_memory.verify_pairs "$(OUT)" "$(SOURCES)" "$(CACHE)"
	$(PY) -m e5_memory.pair_audit "$(OUT)" "$(FLAT)" "$(DEEP)" "$(SOURCES)"
diagnostics:
	$(PY) siblings.py "$(FLAT)" "$(DEEP)" "$(OUT)" "$(SOURCES)"
	$(PY) diagnostics.py "$(FLAT)" "$(DEEP)" "$(OUT)" "$(SOURCES)"
page:
	$(PY) page.py "$(FLAT)" "$(DEEP)" "$(OUT)"
