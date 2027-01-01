# All paths can be redirected. Use a fresh output directory.
SOURCES ?= $(HOME)/data/research/memory-eval/sources
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00611/001_reference
EVAL = ../../memory-eval
export TMPDIR ?= /tmp
FLAGS = -k 4 --system notebook --system recent --system random --random-seed 610
EXAMPLE = ../dev/memory_eval/example.py

.PHONY: all check run verify
all: run
	$(MAKE) verify replay

check:
	$(EVAL) check --sources "$(SOURCES)"
	python3 -B check_placement.py "$(SOURCES)/nolima"

run: check
	mkdir -p "$(OUT)"
	$(EVAL) run local --sizes 16,256,4096 --seeds 610 $(FLAGS) --out "$(OUT)/local"
	$(EVAL) run mqar --sizes 16,256,4096 --seeds 610 --system notebook --system empty --reader $(EXAMPLE) --out "$(OUT)/copy"
	$(EVAL) run public --data "$(SOURCES)" $(FLAGS) --out "$(OUT)/public"
	$(MAKE) fixed

verify:
	python3 -B verify.py "$(OUT)"

# Optional UI. Run from a checkout with the F590 venv and local pinned weights.
READER_OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00611/003_reader_interface
.PHONY: reader page
reader:
	cd ../.. && CUDA_VISIBLE_DEVICES=0 llm-fundamentals/dev/venv/bin/python ./memory-eval run bridges --system oracle --system empty --system notebook --reader qwen --sizes 16 --out "$(READER_OUT)"

page:
	python3 -B page.py "$(OUT)" "$(READER_OUT)"

.PHONY: fixed
fixed:
	python3 -B check_placement.py "$(SOURCES)/nolima"
	$(EVAL) run nolima-fixed --data "$(SOURCES)/nolima" $(FLAGS) --out "$(OUT)/fixed"

.PHONY: replay
replay:
	python3 -B replay.py "$(OUT)" "$(SOURCES)"
