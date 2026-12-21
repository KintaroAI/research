# Task 00231. Resume each original optimizer once, from 60k to 480k.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00216
PREVIOUS ?= $(DATA)/exp_00207
TWENTY ?= $(DATA)/exp_00214
LATEST ?= $(DATA)/exp_00212
RANDOM_INPUT ?= $(DATA)/exp_00215
MIXED ?= $(DATA)/exp_00170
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
MATCH = $(INPUTS) --twenty "$(abspath $(TWENTY))" --random "$(abspath $(RANDOM_INPUT))"
SOURCES = $(MATCH) --latest "$(abspath $(LATEST))"
PREDICT = $(GPU) CUDA_VISIBLE_DEVICES=$(EVALCARD) $(TORCH) -Bu twenty_eval.py $(INPUTS) --mixed "$(abspath $(MIXED))"
TESTS = tests/test_long_bank.py tests/test_router*.py tests/test_twenty*.py tests/test_slow*.py tests/test_latest*.py tests/test_correction*.py tests/test_shuffle*.py tests/test_coop*.py tests/test_motion*.py tests/test_composite*.py

.PHONY: test regression parity run score tables check media verify

test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider $(TESTS)

regression:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider $(TESTS) tests/test_sparse*.py tests/test_spare*.py \
	  tests/test_recruit*.py tests/test_orbit.py tests/test_learning_mask.py tests/test_fixed_mask*.py

parity: parity1 parity2
parity%:
	cd ../dev && $(GPU) CUDA_VISIBLE_DEVICES=$(CARD$*) $(TORCH) -Bu long_bank.py --parity --previous "$(abspath $(PREVIOUS))" --seed $*

run: seed1 seed2
seed%:
	@mkdir -p "$(DEST)"
	@cd ../dev && set -e; for arm in Twenty Solo Random; do \
	  run=$${arm}_s$*; test ! -e "$(DEST)/$$run" || exit 1; rc=0; \
	  $(GPU) CUDA_VISIBLE_DEVICES=$(CARD$*) $(TORCH) -Bu long_bank.py $(SOURCES) \
	    --arm $$arm --seed $* >"$(DEST)/$$run.log" 2>&1 || rc=$$?; \
	  echo $$rc >"$(DEST)/$$run.status"; test $$rc = 0 || exit $$rc; done

score verify:
	cd ../dev && set -e; for seed in 2 1; do for arm in Twenty Solo Random; do \
	  $(PREDICT) --end 480000 --arm $$arm --seed $$seed $(if $(filter verify,$@),--verify); done; done

tables:
	cd ../dev && $(CPU) router_tables.py $(SOURCES) --end 480000

check:
	cd ../dev && $(CPU) long_check.py $(SOURCES) --end 480000

media:
	mkdir -p "$(abspath $(IMAGES))" "$(DEST)/videos"
	cd ../dev && $(CPU) router_media.py $(MATCH) --end 480000 --images "$(abspath $(IMAGES))"
