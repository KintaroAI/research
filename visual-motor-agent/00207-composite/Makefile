# Task 00222. Run locally in a fresh OUT folder and copy to the archive afterward.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00207
DEST := $(abspath $(OUT))
IMAGES ?= $(DEST)/images
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
PYTHON ?= ./venv/bin/python
CARD1 ?= 0
CARD2 ?= 1
EVALCARD ?= $(CARD2)
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
PREDICT = $(GPU) CUDA_VISIBLE_DEVICES=$(EVALCARD) $(TORCH) -Bu composite_eval.py --out "$(DEST)"
ARMS = Dense Fixed Learned

.PHONY: test parity run score check tables media latency recount

test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_composite*.py

parity: parity1 parity2
parity%:
	cd ../dev && $(GPU) CUDA_VISIBLE_DEVICES=$(CARD$*) $(TORCH) -Bu composite_parity.py

run: seed1 seed2
seed%:
	@mkdir -p "$(DEST)"
	@cd ../dev && set -e; for arm in $(ARMS); do \
	  run=$${arm}_s$*; test ! -e "$(DEST)/$$run" || exit 1; rc=0; \
	  $(GPU) CUDA_VISIBLE_DEVICES=$(CARD$*) $(TORCH) -Bu composite_train.py --out "$(DEST)" \
	    --arm "$$arm" --seed $* >"$(DEST)/$$run.log" 2>&1 || rc=$$?; \
	  echo $$rc >"$(DEST)/$$run.status"; test $$rc -eq 0 || exit $$rc; \
	done

score:
	@cd ../dev && set -e; for run in Dense_s1 Dense_s2 Fixed_s1 Fixed_s2 Learned_s2 Learned_s1; do \
	  $(PREDICT) --run "$$run"; \
	done

latency:
	cd ../dev && $(PREDICT) --run latency

check:
	cd ../dev && $(CPU) composite_check.py --out "$(DEST)"

tables:
	cd ../dev && $(CPU) composite_tables.py --out "$(DEST)"
	cd ../dev && $(CPU) composite_probe.py --out "$(DEST)"

recount:
	cd ../dev && $(CPU) composite_recount.py --out "$(DEST)"

media:
	mkdir -p "$(abspath $(IMAGES))" "$(DEST)/videos"
	cd ../dev && $(CPU) composite_media.py --out "$(DEST)" --images "$(abspath $(IMAGES))"
	cd ../dev && $(CPU) composite_routes.py --out "$(DEST)" --images "$(abspath $(IMAGES))"
