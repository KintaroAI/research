PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
BASE ?= $(ROOT)/exp_00064
PLAIN ?= $(ROOT)/exp_00068
ALTERED ?= $(ROOT)/exp_00074
OUT ?= $(ROOT)/exp_00087
.PHONY: test run verify page audit
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_smaller_shifts test_third_branch test_swapped_vowels test_third_text test_short_returns
run verify page:
	$(PYTHON) -B ../dev/smaller_shifts.py $@ --base "$(BASE)" --plain "$(PLAIN)" --altered "$(ALTERED)" --out "$(OUT)"
audit:
	CUDA_VISIBLE_DEVICES= $(PYTHON) -B ../dev/verify_smaller_shifts.py --base "$(BASE)" --plain "$(PLAIN)" --altered "$(ALTERED)" --out "$(OUT)"
