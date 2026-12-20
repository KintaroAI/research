# Task 00223. Use a fresh local OUT and the unchanged vm-00207 results.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00208
PREVIOUS ?= $(DATA)/exp_00207
DEST := $(abspath $(OUT))
REFERENCE := $(abspath $(PREVIOUS))
IMAGES ?= $(DEST)/images
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
PYTHON ?= ./venv/bin/python
CARD1 ?= 0
CARD2 ?= 1
EVALCARD ?= $(CARD2)
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
INPUTS = --out "$(DEST)" --previous "$(REFERENCE)"
PREDICT = $(GPU) CUDA_VISIBLE_DEVICES=$(EVALCARD) $(TORCH) -Bu motion_eval.py $(INPUTS)
ARMS = Motion Persist

.PHONY: test regression parity run score latency tables check media verify links

test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_motion*.py tests/test_composite*.py

regression:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_motion*.py tests/test_composite*.py \
	  tests/test_sparse*.py tests/test_spare*.py tests/test_recruit*.py tests/test_orbit.py \
	  tests/test_learning_mask.py tests/test_fixed_mask*.py

parity: parity1 parity2
parity%:
	cd ../dev && $(GPU) CUDA_VISIBLE_DEVICES=$(CARD$*) $(TORCH) -Bu motion_model.py --parity

run: seed1 seed2
seed%:
	@mkdir -p "$(DEST)"
	@cd ../dev && set -e; for arm in $(ARMS); do \
	  run=$${arm}_s$*; test ! -e "$(DEST)/$$run" || exit 1; rc=0; \
	  $(GPU) CUDA_VISIBLE_DEVICES=$(CARD$*) $(TORCH) -Bu motion_model.py --out "$(DEST)" \
	    --arm "$$arm" --seed $* >"$(DEST)/$$run.log" 2>&1 || rc=$$?; \
	  echo $$rc >"$(DEST)/$$run.status"; test $$rc -eq 0 || exit $$rc; \
	done

score:
	@cd ../dev && set -e; for run in Motion_s1 Motion_s2 Persist_s2 Persist_s1; do \
	  $(PREDICT) --run "$$run"; \
	done

latency:
	cd ../dev && $(PREDICT) --run latency

tables:
	cd ../dev && $(CPU) motion_eval.py $(INPUTS) --run tables
	cd ../dev && $(CPU) motion_tracking.py $(INPUTS)

check:
	cd ../dev && $(CPU) motion_check.py $(INPUTS)

media:
	mkdir -p "$(abspath $(IMAGES))" "$(DEST)/videos"
	cd ../dev && $(CPU) motion_curves.py --out "$(DEST)" --images "$(abspath $(IMAGES))"
	cd ../dev && $(CPU) motion_media.py $(INPUTS) --images "$(abspath $(IMAGES))"

verify:
	cd ../dev && $(GPU) CUDA_VISIBLE_DEVICES=$(EVALCARD) $(TORCH) -Bu motion_verify.py --out "$(DEST)"

links:
	cd ../dev && $(CPU) motion_links.py --out "$(DEST)" --seed 1
	cd ../dev && $(CPU) motion_links.py --out "$(DEST)" --seed 2
	cmp "$(DEST)/links_s1.json" "$(DEST)/links_s2.json"
