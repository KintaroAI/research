PYTHON ?= ../dev/venv/bin/python
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00033
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_matched_text test_matched_writing test_two_paths
run verify page:
	$(PYTHON) -B ../dev/matched_writing.py $@ --out "$(OUT)"

.PHONY: manifest
manifest:
	$(PYTHON) -B ../dev/write_checksums.py "$(OUT)"
