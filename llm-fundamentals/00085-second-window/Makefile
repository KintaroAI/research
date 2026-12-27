PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
BASE ?= $(ROOT)/exp_00067
PILOT ?= $(ROOT)/exp_00082
PRIOR ?= $(ROOT)/exp_00074
OUT ?= $(ROOT)/exp_00085
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_second_window test_copy_window test_third_branch test_swapped_vowels test_third_text test_cold_start test_short_returns
run verify page:
	$(PYTHON) -B ../dev/second_window.py $@ --base "$(BASE)" --prior "$(PRIOR)" --pilot "$(PILOT)" --out "$(OUT)"
LAST ?= $(ROOT)/exp_00081
.PHONY: playback
playback:
	$(PYTHON) -B ../dev/branch_playback.py --prior "$(PRIOR)" --last "$(LAST)" --pilot "$(PILOT)" --out "$(OUT)"
