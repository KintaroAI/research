# Task 00225. Frozen evaluation only. Use an empty local OUT folder.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00210
PREVIOUS ?= $(DATA)/exp_00207
MOTION ?= $(DATA)/exp_00208
COOP ?= $(DATA)/exp_00209
DEST := $(abspath $(OUT))
IMAGES ?= $(DEST)/images
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
PYTHON ?= ./venv/bin/python
EVALCARD ?= 1
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
INPUTS = --out "$(DEST)" --previous "$(abspath $(PREVIOUS))" --motion "$(abspath $(MOTION))" --coop "$(abspath $(COOP))"
PREDICT = $(GPU) CUDA_VISIBLE_DEVICES=$(EVALCARD) $(TORCH) -Bu shuffle_eval.py $(INPUTS)
RUNS = Coop_s1 Coop_s2 Persist_s1 Persist_s2 Fixed_s1 Fixed_s2
TESTS = tests/test_shuffle*.py tests/test_coop*.py tests/test_motion*.py tests/test_composite*.py

.PHONY: test regression run tables check media verify

test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider $(TESTS)

regression:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider $(TESTS) tests/test_sparse*.py tests/test_spare*.py \
	  tests/test_recruit*.py tests/test_orbit.py tests/test_learning_mask.py tests/test_fixed_mask*.py

run:
	@mkdir -p "$(DEST)"
	@cd ../dev && set -e; for name in $(RUNS); do \
	  test ! -e "$(DEST)/$$name" || exit 1; rc=0; \
	  $(PREDICT) --name "$$name" >"$(DEST)/$$name.log" 2>&1 || rc=$$?; \
	  echo $$rc >"$(DEST)/$$name.status"; test $$rc -eq 0 || exit $$rc; \
	done

tables:
	cd ../dev && $(CPU) shuffle_tables.py $(INPUTS)

check:
	cd ../dev && $(CPU) shuffle_check.py $(INPUTS)

media:
	mkdir -p "$(abspath $(IMAGES))" "$(DEST)/videos"
	cd ../dev && $(CPU) shuffle_curves.py --out "$(DEST)" --images "$(abspath $(IMAGES))"
	cd ../dev && $(CPU) shuffle_examples.py --out "$(DEST)" --coop "$(abspath $(COOP))" --images "$(abspath $(IMAGES))"
	cd ../dev && $(CPU) shuffle_media.py $(INPUTS) --images "$(abspath $(IMAGES))"

verify:
	@cd ../dev && set -e; for name in $(RUNS); do $(PREDICT) --name "$$name" --verify; done
