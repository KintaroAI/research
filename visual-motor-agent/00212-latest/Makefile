# Task 00227. Use a fresh local OUT and the unchanged vm-00207 and vm-00211 archives.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00212
PREVIOUS ?= $(DATA)/exp_00207
REPLAY ?= $(DATA)/exp_00211
DEST := $(abspath $(OUT))
IMAGES ?= $(DEST)/images
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
PYTHON ?= ./venv/bin/python
CARD1 ?= 0
CARD2 ?= 1
EVALCARD ?= $(CARD2)
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
INPUTS = --out "$(DEST)" --previous "$(abspath $(PREVIOUS))"
MATCH = $(INPUTS) --replay "$(abspath $(REPLAY))"
PREDICT = $(GPU) CUDA_VISIBLE_DEVICES=$(EVALCARD) $(TORCH) -Bu latest_eval.py $(INPUTS)
TESTS = tests/test_latest*.py tests/test_correction*.py tests/test_shuffle*.py tests/test_coop*.py tests/test_motion*.py tests/test_composite*.py

.PHONY: test regression parity run score tables check media verify

test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider $(TESTS)

regression:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider $(TESTS) tests/test_sparse*.py tests/test_spare*.py \
	  tests/test_recruit*.py tests/test_orbit.py tests/test_learning_mask.py tests/test_fixed_mask*.py

parity: parity1 parity2
parity%:
	cd ../dev && $(GPU) CUDA_VISIBLE_DEVICES=$(CARD$*) $(TORCH) -Bu latest_model.py --parity --previous "$(abspath $(PREVIOUS))" --seed $*

run: seed1 seed2
seed%:
	@mkdir -p "$(DEST)"
	@cd ../dev && set -e; run=Latest_s$*; test ! -e "$(DEST)/$$run" || exit 1; rc=0; \
	  $(GPU) CUDA_VISIBLE_DEVICES=$(CARD$*) $(TORCH) -Bu latest_model.py $(MATCH) \
	    --seed $* >"$(DEST)/$$run.log" 2>&1 || rc=$$?; \
	  echo $$rc >"$(DEST)/$$run.status"; exit $$rc

score:
	cd ../dev && $(PREDICT) --seed 2
	cd ../dev && $(PREDICT) --seed 1

tables:
	cd ../dev && $(CPU) latest_tables.py $(MATCH)

check:
	cd ../dev && $(CPU) latest_check.py $(MATCH)

media:
	mkdir -p "$(abspath $(IMAGES))" "$(DEST)/videos"
	cd ../dev && $(CPU) latest_media.py $(MATCH) --images "$(abspath $(IMAGES))"

verify:
	cd ../dev && $(PREDICT) --seed 2 --verify
	cd ../dev && $(PREDICT) --seed 1 --verify
