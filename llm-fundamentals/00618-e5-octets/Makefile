BASE ?= $(HOME)/data/research/llm-fundamentals
SCAN ?= $(BASE)/exp_00612/001_flat
SHORTREF ?= $(BASE)/exp_00615/001_short
THREE ?= $(BASE)/exp_00617/001_parents
SHORT ?= $(BASE)/exp_00615/vectors
LONG ?= $(BASE)/exp_00612/vectors
SOURCES ?= $(HOME)/data/research/memory-eval/sources
OUT ?= $(BASE)/exp_00618/001_octets
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export E5_CACHE=$(SHORT)
export E5_LONG=$(LONG)
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -B
EVAL=$(PY) ../../memory-eval
ARMS=$(foreach name,long_scan mean_group octets,--system ../dev/e5_memory/$(name).py)
.NOTPARALLEL:
.PHONY: all setup check score verify analyze page
all: setup check score verify analyze page
setup:
	$(EVAL) check --sources "$(SOURCES)"
	$(PY) -m unittest e5_memory.test_parents e5_memory.test_octets
check:
	$(PY) -m e5_memory.octet_check "$(SOURCES)" "$(SCAN)" "$(SHORTREF)" "$(THREE)" "$(OUT)"
score:
	$(EVAL) run local --sizes 16,256,4096 $(ARMS) --out "$(OUT)/local"
	$(EVAL) run mqar --sizes 16,256,4096 $(ARMS) --reader ../dev/memory_eval/example.py --out "$(OUT)/copy"
	$(EVAL) run nolima-fixed --data "$(SOURCES)/nolima" $(ARMS) --out "$(OUT)/fixed"
	$(EVAL) run public --data "$(SOURCES)" $(ARMS) --out "$(OUT)/public"
verify:
	$(PY) -m e5_memory.verify_octets "$(OUT)" "$(SOURCES)" "$(SHORT)" "$(LONG)" "$(THREE)" "$(SCAN)"
analyze:
	$(PY) analysis.py "$(OUT)" "$(SOURCES)"
page:
	$(PY) page.py "$(OUT)" "$(SHORTREF)"
