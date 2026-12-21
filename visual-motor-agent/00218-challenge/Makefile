# Task 00233. Three learners selected by error with a read-only challenger.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00218
PREVIOUS ?= $(DATA)/exp_00207
LATEST ?= $(DATA)/exp_00212
CLOCK ?= $(DATA)/exp_00217
ENDS ?= 60000 420000
DEST := $(abspath $(OUT))
IMAGES ?= $(DEST)/images
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
PYTHON ?= ./venv/bin/python
CARD1 ?= 0
CARD2 ?= 1
EVALCARD ?= $(CARD2)
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
EVAL = $(GPU) CUDA_VISIBLE_DEVICES=$(EVALCARD) $(TORCH) -Bu
INPUTS = --out "$(DEST)" --previous "$(abspath $(PREVIOUS))"
SOURCES = $(INPUTS) --clock "$(abspath $(CLOCK))" --latest "$(abspath $(LATEST))"
ARMS = Warm Cold WarmRandom ColdRandom
TESTS = tests/test_challenge*.py tests/test_clock_*.py tests/test_long_bank.py tests/test_router*.py tests/test_twenty*.py tests/test_slow*.py tests/test_latest*.py tests/test_correction*.py tests/test_shuffle*.py tests/test_coop*.py tests/test_motion*.py tests/test_composite*.py

.PHONY: test regression parity run score tables check memory media verify

test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider $(TESTS)

regression:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider $(TESTS) tests/test_sparse*.py tests/test_spare*.py \
	  tests/test_recruit*.py tests/test_orbit.py tests/test_learning_mask.py tests/test_fixed_mask*.py

parity: parity1 parity2
parity%:
	cd ../dev && $(GPU) CUDA_VISIBLE_DEVICES=$(CARD$*) $(TORCH) -Bu challenge_bank.py --parity \
	  --previous "$(abspath $(PREVIOUS))" --clock "$(abspath $(CLOCK))" --seed $*

# Each control follows its own policy's intervention schedule.
run: execute-Warm1 execute-Warm2 execute-Cold1 execute-Cold2
execute-Warm1 execute-Cold1: SEED = 1
execute-Warm2 execute-Cold2: SEED = 2
execute-%:
	@mkdir -p "$(DEST)"
	@cd ../dev && set -e; for arm in $(subst $(SEED),,$*) $(subst $(SEED),,$*)Random; do \
	  run=$${arm}_s$(SEED); test ! -e "$(DEST)/$$run" || exit 1; rc=0; \
	  $(GPU) CUDA_VISIBLE_DEVICES=$(CARD$(SEED)) $(TORCH) -Bu challenge_bank.py $(SOURCES) \
	    --arm $$arm --seed $(SEED) >"$(DEST)/$$run.log" 2>&1 || rc=$$?; \
	  echo $$rc >"$(DEST)/$$run.status"; test $$rc = 0 || exit $$rc; done

score verify:
	cd ../dev && set -e; for end in $(ENDS); do for seed in 2 1; do for arm in $(ARMS); do \
	  $(EVAL) challenge_eval.py $(INPUTS) --end $$end --seed $$seed --arm $$arm $(if $(filter verify,$@),--verify); \
	done; done; done
	$(if $(filter verify,$@),$(MAKE) memory VERIFY=--verify)

memory:
	cd ../dev && set -e; for end in $(ENDS); do \
	  ticks=$$end; if [ "$$end" = 60000 ]; then ticks="0 60000"; fi; \
	  for tick in $$ticks; do for seed in 2 1; do for arm in $(ARMS); do \
	    $(EVAL) challenge_memory.py $(INPUTS) --tick $$tick --seed $$seed --arm $$arm $(VERIFY); \
	  done; done; done; \
	done

tables:
	cd ../dev && set -e; for end in $(ENDS); do \
	  $(CPU) challenge_tables.py $(INPUTS) --end $$end; \
	  $(CPU) challenge_memory.py $(INPUTS) --end $$end; \
	done

check:
	cd ../dev && set -e; for end in $(ENDS); do \
	  $(CPU) challenge_training.py $(SOURCES) --end $$end; \
	  $(CPU) challenge_check.py $(INPUTS) --end $$end; \
	done

media:
	mkdir -p "$(abspath $(IMAGES))" "$(DEST)/videos"
	cd ../dev && set -e; for end in $(ENDS); do \
	  $(CPU) challenge_media.py --out "$(DEST)" --end $$end --images "$(abspath $(IMAGES))"; \
	done
