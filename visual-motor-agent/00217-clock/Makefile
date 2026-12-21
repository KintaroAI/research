# Task 00232. Mix two private Transformers equally, redrawing every 16 ticks.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00217
PREVIOUS ?= $(DATA)/exp_00207
TWENTY ?= $(DATA)/exp_00214
LATEST ?= $(DATA)/exp_00212
RANDOM_INPUT ?= $(DATA)/exp_00215
LONG_BANK ?= $(DATA)/exp_00216
ENDS ?= 60000 480000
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
MATCH = --out "$(DEST)" --random "$(abspath $(RANDOM_INPUT))" --long-bank "$(abspath $(LONG_BANK))"
SOURCES = $(INPUTS) --latest "$(abspath $(LATEST))"
PREDICT = $(GPU) CUDA_VISIBLE_DEVICES=$(EVALCARD) $(TORCH) -Bu clock_eval.py $(INPUTS) --mixed "$(abspath $(MIXED))"
TESTS = tests/test_clock_*.py tests/test_router*.py tests/test_twenty*.py tests/test_slow*.py tests/test_latest*.py tests/test_correction*.py tests/test_shuffle*.py tests/test_coop*.py tests/test_motion*.py tests/test_composite*.py

.PHONY: test regression parity run score tables check media verify

test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider $(TESTS)

regression:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider $(TESTS) tests/test_sparse*.py tests/test_spare*.py \
	  tests/test_recruit*.py tests/test_orbit.py tests/test_learning_mask.py tests/test_fixed_mask*.py

parity: parity1 parity2
parity%:
	cd ../dev && $(GPU) CUDA_VISIBLE_DEVICES=$(CARD$*) $(TORCH) -Bu clock_bank.py --parity --previous "$(abspath $(PREVIOUS))" --seed $*

run: seed1 seed2
seed%:
	@mkdir -p "$(DEST)"
	@cd ../dev && set -e; for arm in Clock; do \
	  run=$${arm}_s$*; test ! -e "$(DEST)/$$run" || exit 1; rc=0; \
	  $(GPU) CUDA_VISIBLE_DEVICES=$(CARD$*) $(TORCH) -Bu clock_bank.py $(SOURCES) \
	    --seed $* >"$(DEST)/$$run.log" 2>&1 || rc=$$?; \
	  echo $$rc >"$(DEST)/$$run.status"; test $$rc = 0 || exit $$rc; done

score verify:
	cd ../dev && set -e; for end in $(ENDS); do for seed in 2 1; do \
	  $(PREDICT) --end $$end --seed $$seed $(if $(filter verify,$@),--verify); done; done

tables:
	cd ../dev && set -e; for end in $(ENDS); do \
	  $(CPU) clock_tables.py $(MATCH) --end $$end; done

check:
	cd ../dev && set -e; for end in $(ENDS); do \
	  $(CPU) clock_check.py $(MATCH) --previous "$(abspath $(PREVIOUS))" --mixed "$(abspath $(MIXED))" --end $$end; done

media:
	mkdir -p "$(abspath $(IMAGES))" "$(DEST)/videos"
	cd ../dev && set -e; for end in $(ENDS); do \
	  $(CPU) clock_media.py $(MATCH) --twenty "$(abspath $(TWENTY))" --end $$end \
	    --images "$(abspath $(IMAGES))"; done
