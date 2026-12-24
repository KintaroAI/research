# Task 00417. Use an empty output directory.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00402
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
REVERSE ?= $(DATA)/exp_00243
PREVIOUS401 ?= $(DATA)/exp_00401
CARD ?= 1
EVAL_CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
CUDA = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
GPU = $(CUDA) CUDA_VISIBLE_DEVICES=$(CARD) $(TORCH) -Bu
OTHER = $(CUDA) CUDA_VISIBLE_DEVICES=$(EVAL_CARD) $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
MODEL = $(DEST) --vision "$(abspath $(VISION))"
.PHONY: inputs train eval check scores media test run
inputs:
	mkdir -p "$(OUT)"
	cd "$(DEV)" && $(CPU) longthird_inputs.py --out "$(abspath $(OUT))/stream" --previous "$(abspath $(PREVIOUS401))"
train:
	cd "$(DEV)" && $(GPU) longthird.py $(MODEL) --discs "$(abspath $(DISCS))" --reverse "$(abspath $(REVERSE))"
eval:
	cd "$(DEV)" && $(OTHER) longthird_eval.py $(MODEL) $(FOLLOW)
check:
	cd "$(DEV)" && $(GPU) longthird_check.py $(MODEL) --previous "$(abspath $(PREVIOUS401))"
scores:
	cd "$(DEV)" && $(CPU) longthird_scores.py $(DEST)
media:
	cd "$(DEV)" && $(CPU) longthird_media.py $(DEST)
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_longthird*.py tests/test_thirdworld*.py tests/test_newcomer*.py tests/test_tencontest*.py
run:
	$(MAKE) inputs
	$(MAKE) train
	$(MAKE) eval
	$(MAKE) check
	$(MAKE) scores
	$(MAKE) media
