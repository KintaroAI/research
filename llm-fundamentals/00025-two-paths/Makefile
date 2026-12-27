PYTHON ?= ../dev/venv/bin/python
SOURCE ?= $(HOME)/data/research/llm-fundamentals/exp_00022
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00025
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 6
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_two_paths
run verify page:
	$(PYTHON) -B ../dev/two_paths.py $@ --source "$(SOURCE)" --out "$(OUT)"

.PHONY: manifest
manifest:
	$(PYTHON) -B ../dev/write_checksums.py "$(OUT)"
