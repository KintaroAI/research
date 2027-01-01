BASE ?= $(HOME)/data/research/llm-fundamentals
LONGFLAT ?= $(BASE)/exp_00612/001_flat
LONGPAIRS ?= $(BASE)/exp_00614/001_pairs
REF ?= $(BASE)/exp_00615/001_short
MODEL ?= $(BASE)/exp_00612/frozen_e5
SHORT ?= $(BASE)/exp_00615/vectors
TOP ?= $(BASE)/exp_00616/vectors
SOURCES ?= $(HOME)/data/research/memory-eval/sources
OUT ?= $(BASE)/exp_00617/001_parents
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
export E5_CACHE=$(SHORT)
export ABCD_CACHE=$(TOP)
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -B
EVAL=$(PY) ../../memory-eval
DIRECT ?= $(BASE)/exp_00616/001_direct
WORK ?= $(BASE)/exp_00617/training
export PARENT_MODEL=$(OUT)/parent.pt
ARMS=$(foreach kind,quad mean learned,$(foreach arm,time group,--system ../dev/e5_memory/$(kind)_$(arm).py))
.NOTPARALLEL:
.PHONY: all setup data train check score verify analyze page
all: setup data train check score verify analyze page
setup:
	$(EVAL) check --sources "$(SOURCES)"
	$(PY) -m unittest e5_memory.test_quads e5_memory.test_parents
data:
	$(PY) -m e5_memory.parent_data "$(MODEL)" "$(TOP)" "$(WORK)"
train:
	$(PY) -m e5_memory.parent_train "$(WORK)" "$(OUT)"
check:
	$(PY) -m e5_memory.parent_check "$(SOURCES)" "$(REF)" "$(DIRECT)" "$(OUT)"
score:
	$(EVAL) run local --sizes 16,256,4096 $(ARMS) --out "$(OUT)/local"
	$(EVAL) run mqar --sizes 16,256,4096 $(ARMS) --reader ../dev/memory_eval/example.py --out "$(OUT)/copy"
	$(EVAL) run nolima-fixed --data "$(SOURCES)/nolima" $(ARMS) --out "$(OUT)/fixed"
	$(EVAL) run public --data "$(SOURCES)" $(ARMS) --out "$(OUT)/public"
verify:
	$(PY) -m e5_memory.verify_parents "$(OUT)" "$(SOURCES)" "$(SHORT)" "$(TOP)" "$(REF)" "$(DIRECT)"
analyze:
	$(PY) analysis.py "$(OUT)" "$(REF)" "$(DIRECT)" "$(SOURCES)"
page:
	$(PY) page.py "$(OUT)" "$(REF)"
