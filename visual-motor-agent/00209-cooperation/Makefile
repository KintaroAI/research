# Task 00224. Use a fresh local OUT and the unchanged vm-00207 and vm-00208 archives.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00209
PREVIOUS ?= $(DATA)/exp_00207
MOTION ?= $(DATA)/exp_00208
DEST := $(abspath $(OUT))
IMAGES ?= $(DEST)/images
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
PYTHON ?= ./venv/bin/python
CARD1 ?= 0
CARD2 ?= 1
EVALCARD ?= $(CARD2)
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
INPUTS = --out "$(DEST)" --previous "$(abspath $(PREVIOUS))" --motion "$(abspath $(MOTION))"
PREDICT = $(GPU) CUDA_VISIBLE_DEVICES=$(EVALCARD) $(TORCH) -Bu coop_eval.py $(INPUTS)
TESTS = tests/test_coop*.py tests/test_motion*.py tests/test_composite*.py

.PHONY: test regression parity run score latency tables check media verify

test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider $(TESTS)

regression:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider $(TESTS) tests/test_sparse*.py tests/test_spare*.py \
	  tests/test_recruit*.py tests/test_orbit.py tests/test_learning_mask.py tests/test_fixed_mask*.py

parity: parity1 parity2
parity%:
	cd ../dev && $(GPU) CUDA_VISIBLE_DEVICES=$(CARD$*) $(TORCH) -Bu coop_model.py --parity

run: seed1 seed2
seed%:
	@mkdir -p "$(DEST)"
	@cd ../dev && set -e; run=Coop_s$*; test ! -e "$(DEST)/$$run" || exit 1; rc=0; \
	  $(GPU) CUDA_VISIBLE_DEVICES=$(CARD$*) $(TORCH) -Bu coop_model.py --out "$(DEST)" \
	    --seed $* >"$(DEST)/$$run.log" 2>&1 || rc=$$?; \
	  echo $$rc >"$(DEST)/$$run.status"; exit $$rc

score:
	cd ../dev && $(PREDICT) --run Coop_s2
	cd ../dev && $(PREDICT) --run Coop_s1

latency:
	cd ../dev && $(PREDICT) --run latency

tables:
	cd ../dev && $(CPU) coop_eval.py $(INPUTS) --run tables
	cd ../dev && $(CPU) coop_tracking.py $(INPUTS)
	cd ../dev && $(CPU) coop_conflicts.py --out "$(DEST)" --motion "$(abspath $(MOTION))"
	cd ../dev && $(CPU) coop_flips.py --out "$(DEST)"

check:
	cd ../dev && $(CPU) coop_check.py $(INPUTS)

media:
	mkdir -p "$(abspath $(IMAGES))" "$(DEST)/videos"
	cd ../dev && $(CPU) motion_curves.py --cooperation --out "$(DEST)" --images "$(abspath $(IMAGES))"
	cd ../dev && $(CPU) coop_media.py $(INPUTS) --images "$(abspath $(IMAGES))"

verify:
	cd ../dev && $(PREDICT) --run verify
