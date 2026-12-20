# Task 00228. Repeat the vm-00212 lives on the same devices and track a passive slow copy.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00213
PREVIOUS ?= $(DATA)/exp_00207
REPLAY ?= $(DATA)/exp_00211
LATEST ?= $(DATA)/exp_00212
MIXED ?= $(DATA)/exp_00170
AUTOMATIC ?= $(DATA)/exp_00200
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
PAIRED = $(INPUTS) --latest "$(abspath $(LATEST))"
MATCH = $(PAIRED) --replay "$(abspath $(REPLAY))"
PREDICT = $(GPU) CUDA_VISIBLE_DEVICES=$(EVALCARD) $(TORCH) -Bu slow_eval.py $(PAIRED)
SWITCH = $(GPU) CUDA_VISIBLE_DEVICES=$(EVALCARD) $(TORCH) -Bu slow_switch.py $(INPUTS) --mixed "$(abspath $(MIXED))"
TESTS = tests/test_slow*.py tests/test_latest*.py tests/test_correction*.py tests/test_shuffle*.py tests/test_coop*.py tests/test_motion*.py tests/test_composite*.py

.PHONY: test regression parity run score tables check media verify trace switches worlds

test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider $(TESTS)

regression:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider $(TESTS) tests/test_sparse*.py tests/test_spare*.py \
	  tests/test_recruit*.py tests/test_orbit.py tests/test_learning_mask.py tests/test_fixed_mask*.py

parity: parity1 parity2
parity%:
	cd ../dev && $(GPU) CUDA_VISIBLE_DEVICES=$(CARD$*) $(TORCH) -Bu slow_model.py --parity --previous "$(abspath $(PREVIOUS))" --seed $*

run: seed1 seed2
seed%:
	@mkdir -p "$(DEST)"
	@cd ../dev && set -e; run=Latest_s$*; test ! -e "$(DEST)/$$run" || exit 1; rc=0; \
	  $(GPU) CUDA_VISIBLE_DEVICES=$(CARD$*) $(TORCH) -Bu slow_model.py $(MATCH) \
	    --seed $* >"$(DEST)/$$run.log" 2>&1 || rc=$$?; \
	  echo $$rc >"$(DEST)/$$run.status"; exit $$rc

score:
	cd ../dev && $(PREDICT) --seed 2
	cd ../dev && $(PREDICT) --seed 1

tables:
	cd ../dev && $(CPU) slow_tables.py $(MATCH)

check:
	cd ../dev && $(CPU) slow_check.py $(MATCH)

media:
	mkdir -p "$(abspath $(IMAGES))" "$(DEST)/videos"
	cd ../dev && $(CPU) slow_media.py $(MATCH) --images "$(abspath $(IMAGES))"

trace:
	cd ../dev && $(SWITCH) --mode trace

switches:
	mkdir -p "$(abspath $(IMAGES))" "$(DEST)/videos"
	cd ../dev && $(CPU) slow_switch.py --out "$(DEST)" --mixed "$(abspath $(MIXED))" --images "$(abspath $(IMAGES))" --mode render

worlds:
	mkdir -p "$(DEST)/videos"
	cd ../dev && $(CPU) slow_worlds.py --out "$(DEST)" --mixed "$(abspath $(MIXED))" --automatic "$(abspath $(AUTOMATIC))"

verify:
	cd ../dev && $(PREDICT) --seed 2 --verify
	cd ../dev && $(PREDICT) --seed 1 --verify
	cd ../dev && $(SWITCH) --mode verify
