# Task 00435. Use an empty OUT and PCI bus device order.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00420
VISION ?= $(DATA)/exp_00222
SELFPLAY ?= $(DATA)/exp_00419
CARD ?= 1
EVAL_CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
CUDA = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
GPU = $(CUDA) CUDA_VISIBLE_DEVICES=$(CARD) $(TORCH) -Bu
EVAL = $(CUDA) CUDA_VISIBLE_DEVICES=$(EVAL_CARD) $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))" --parent "$(abspath $(SELFPLAY))"
MODEL = $(BASE) --vision "$(abspath $(VISION))"
.PHONY: test train verify eval scores media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_cursorloop*.py tests/test_selfplay*.py tests/test_square*.py tests/test_salience*.py
train:
	cd "$(DEV)" && $(GPU) cursorloop_train.py $(MODEL)
verify:
	cd "$(DEV)" && $(CPU) cursorloop_verify.py $(BASE)
eval:
	cd "$(DEV)" && $(EVAL) cursorloop_eval.py $(MODEL) $(FOLLOW)
scores:
	cd "$(DEV)" && $(CPU) cursorloop_scores.py $(BASE)
media:
	cd "$(DEV)" && $(CPU) cursorloop_media.py $(BASE)
run:
	$(MAKE) train
	$(MAKE) verify
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) media
