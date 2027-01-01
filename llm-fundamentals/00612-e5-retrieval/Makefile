SOURCES ?= $(HOME)/data/research/memory-eval/sources
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00612/001_flat
REF ?= $(HOME)/data/research/llm-fundamentals/exp_00611/001_reference
SCRATCH ?= /tmp/e5ref
MODEL ?= $(SCRATCH)/model
CACHE ?= $(SCRATCH)/vectors
export CUDA_VISIBLE_DEVICES=0
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$(abspath ../dev)
export E5_CACHE=$(CACHE)
PY=../dev/venv/bin/python -B
EVAL=$(PY) ../../memory-eval
SYS=../dev/e5_memory/flat.py
.PHONY: all prepare score verify
all: prepare score verify
prepare:
	$(PY) -m unittest e5_memory.test_flat
	$(PY) -m e5_memory.model "$(MODEL)"
	$(EVAL) check --sources "$(SOURCES)"
	$(PY) -m e5_memory.encode --sources "$(SOURCES)" --model "$(MODEL)" --cache "$(CACHE)" --out "$(OUT)"
score:
	$(PY) -m e5_memory.audit check
	$(EVAL) run local --sizes 16,256,4096 --system $(SYS) --out "$(OUT)/local"
	$(EVAL) run mqar --sizes 16,256,4096 --system $(SYS) --reader ../dev/memory_eval/example.py --out "$(OUT)/copy"
	$(EVAL) run public --data "$(SOURCES)" --system $(SYS) --out "$(OUT)/public"
	$(EVAL) run nolima-fixed --data "$(SOURCES)/nolima" --system $(SYS) --out "$(OUT)/fixed"
verify:
	$(PY) -m e5_memory.latency "$(SOURCES)" "$(MODEL)" "$(CACHE)" "$(OUT)"
	$(PY) -m e5_memory.verify_flat "$(OUT)" "$(SOURCES)" "$(CACHE)"
	$(PY) -m e5_memory.audit "$(OUT)" "$(REF)" "$(SOURCES)"
	$(PY) coverage.py "$(REF)" "$(OUT)" "$(SOURCES)"
