# Task 00422. Reproduce in an empty output directory.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00407
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
MILLION ?= $(DATA)/exp_00402
CARD ?= 1
EVAL_CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
CUDA = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
GPU = $(CUDA) CUDA_VISIBLE_DEVICES=$(CARD) $(TORCH) -Bu
EVAL = $(CUDA) CUDA_VISIBLE_DEVICES=$(EVAL_CARD) $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
MODEL = $(DEST) --vision "$(abspath $(VISION))"
START = $(MODEL) --million "$(abspath $(MILLION))" --discs "$(abspath $(DISCS))"
.PHONY: vision train eval verify check scores media test run
vision:
	mkdir -p "$(OUT)"
	cd "$(DEV)" && $(GPU) cursor_vision.py $(MODEL)
train:
	cd "$(DEV)" && $(GPU) cursor_train.py $(START)
eval:
	cd "$(DEV)" && $(EVAL) cursor_eval.py $(MODEL)
verify:
	cd "$(DEV)" && $(GPU) cursor_verify.py $(START)
check:
	cd "$(DEV)" && $(CPU) cursor_check.py $(DEST)
scores:
	cd "$(DEV)" && $(CPU) cursor_scores.py $(DEST)
media:
	cd "$(DEV)" && $(CPU) cursor_media.py $(DEST)
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_cursor*.py tests/test_salience*.py tests/test_ratecontrol*.py
run:
	$(MAKE) vision
	$(MAKE) train
	$(MAKE) eval
	$(MAKE) verify
	$(MAKE) check
	$(MAKE) scores
	$(MAKE) media
