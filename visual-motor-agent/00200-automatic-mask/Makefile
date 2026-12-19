# Task 00215. Use a fresh OUT for a new pass. Complete choices before scoring.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00200
PREVIOUS ?= $(DATA)/exp_00199
MIXED ?= $(DATA)/exp_00170
IMAGE ?= $(OUT)/images/automatic.png
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
PYTHON ?= ./venv/bin/python
CARD ?= 0
THREADS ?= 4
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=$(THREADS) OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
ARGS = --out "$(abspath $(OUT))" --previous "$(abspath $(PREVIOUS))" --mixed "$(abspath $(MIXED))"
JOBS := $(foreach s,1 2,$(addprefix $(s)_,work spare3001 spare3002 spare3003))

.PHONY: choices cost score $(JOBS) tables media test check
choices:
	cd ../dev && $(GPU) auto_mask.py $(ARGS)
cost:
	cd ../dev && $(GPU) auto_mask_cost.py $(ARGS)
score: $(JOBS)
$(JOBS):
	cd ../dev && $(CPU) auto_mask_forecast.py $(ARGS) --seed $(firstword $(subst _, ,$@)) --name $(lastword $(subst _, ,$@))
tables:
	cd ../dev && $(CPU) auto_mask_eval.py $(ARGS)
check:
	cd ../dev && $(CPU) auto_mask_recount.py $(ARGS)
media:
	cd ../dev && $(CPU) auto_mask_media.py $(ARGS) --image "$(abspath $(IMAGE))"
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_auto_mask*.py tests/test_fixed_mask*.py
