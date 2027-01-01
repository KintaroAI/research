# All paths can be redirected. Use a fresh output directory.
SOURCES ?= $(HOME)/data/research/memory-eval/sources
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00611/001_reference
EVAL = ../../memory-eval
export TMPDIR ?= /tmp
FLAGS = -k 4 --system notebook --system recent --system random --random-seed 610
EXAMPLE = ../dev/memory_eval/example.py

.PHONY: all check run verify
all: run
	$(MAKE) verify

check:
	$(EVAL) check --sources "$(SOURCES)"

run: check
	mkdir -p "$(OUT)"
	$(EVAL) run local --sizes 16,256,4096 --seeds 610 $(FLAGS) --out "$(OUT)/local"
	$(EVAL) run mqar --sizes 16,256,4096 --seeds 610 --system notebook --system empty --reader $(EXAMPLE) --out "$(OUT)/copy"
	$(EVAL) run public --data "$(SOURCES)" $(FLAGS) --out "$(OUT)/public"

verify:
	python3 -B verify.py "$(OUT)"
