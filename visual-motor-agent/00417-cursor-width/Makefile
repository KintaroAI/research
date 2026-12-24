# Task 00432. Use an empty OUT. Follow the original PCI device order.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00417
VISION ?= $(DATA)/exp_00222
SQUARES ?= $(DATA)/exp_00411
CARD ?= 1
EVAL_CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
CUDA = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
GPU = $(CUDA) CUDA_VISIBLE_DEVICES=$(CARD) $(TORCH) -Bu
EVAL = $(CUDA) CUDA_VISIBLE_DEVICES=$(EVAL_CARD) $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))" --parent "$(abspath $(SQUARES))"
MODEL = $(BASE) --vision "$(abspath $(VISION))"
TRAIN = $(MODEL)
.PHONY: test train train1 train0 verify verify0 verify1 eval scores media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_cursorwidth*.py tests/test_square*.py tests/test_cursor*.py tests/test_salience*.py
train0:
	cd "$(DEV)" && $(EVAL) cursorwidth_train.py $(TRAIN) --card 0
train1:
	cd "$(DEV)" && $(GPU) cursorwidth_train.py $(TRAIN) --card 1
train:
	$(MAKE) -j2 train0 train1
verify0:
	cd "$(DEV)" && $(EVAL) cursorwidth_verify.py $(TRAIN) --card 0
verify1:
	cd "$(DEV)" && $(GPU) cursorwidth_verify.py $(TRAIN) --card 1
verify:
	$(MAKE) -j2 verify0 verify1
eval:
	cd "$(DEV)" && $(EVAL) cursorwidth_eval.py $(MODEL) $(FOLLOW)
scores:
	cd "$(DEV)" && $(CPU) cursorwidth_scores.py $(BASE)
media:
	cd "$(DEV)" && $(CPU) cursorwidth_media.py $(BASE)
run:
	$(MAKE) train
	$(MAKE) verify
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) media
