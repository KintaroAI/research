# Task 00438. Use a fresh output directory and the original PCI bus device order.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00423
VISION ?= $(DATA)/exp_00222
SQUARES ?= $(DATA)/exp_00411
BLOCKS ?= $(DATA)/exp_00422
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
BOTH = --blocks "$(abspath $(BLOCKS))"
.PHONY: practice practice-audit test Ordinary Explorer train audit verify eval scores media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_cursorpractice*.py tests/test_cursorblock*.py tests/test_cursorfade*.py tests/test_cursorloop*.py tests/test_selfplay*.py tests/test_square*.py tests/test_salience*.py
practice:
	cd "$(DEV)" && $(GPU) cursorpractice_train.py $(MODEL)
practice-audit:
	cd "$(DEV)" && $(GPU) cursorpractice_audit.py $(MODEL)
Ordinary Explorer:
	cd "$(DEV)" && $(GPU) cursorpractice_live.py $(MODEL) --arm $@
train:
	$(MAKE) -j2 Ordinary Explorer
audit:
	cd "$(DEV)" && $(GPU) cursorpractice_verify.py --gpu $(MODEL)
verify:
	cd "$(DEV)" && $(CPU) cursorpractice_verify.py $(BASE)
eval:
	cd "$(DEV)" && $(EVAL) cursorpractice_eval.py $(MODEL) $(BOTH) $(FOLLOW)
scores:
	cd "$(DEV)" && $(CPU) cursorpractice_scores.py $(BASE) $(BOTH)
media:
	cd "$(DEV)" && $(CPU) cursorpractice_media.py --out "$(abspath $(OUT))"
run:
	$(MAKE) practice
	$(MAKE) practice-audit
	$(MAKE) train
	$(MAKE) verify
	$(MAKE) audit
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) media
