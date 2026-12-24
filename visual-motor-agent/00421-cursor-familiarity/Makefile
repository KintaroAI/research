# Task 00436. Use an empty OUT and PCI bus device order.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00421
VISION ?= $(DATA)/exp_00222
SELFPLAY ?= $(DATA)/exp_00419
LOOPS ?= $(DATA)/exp_00420
CARD ?= 1
EVAL_CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
CUDA = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
GPU = $(CUDA) CUDA_VISIBLE_DEVICES=$(CARD) $(TORCH) -Bu
EVAL = $(CUDA) CUDA_VISIBLE_DEVICES=$(EVAL_CARD) $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))" --parent "$(abspath $(SELFPLAY))" --loops "$(abspath $(LOOPS))"
MODEL = $(BASE) --vision "$(abspath $(VISION))"
.PHONY: audit test train verify eval scores media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_cursorfade*.py tests/test_cursorloop*.py tests/test_selfplay*.py tests/test_square*.py tests/test_salience*.py
train:
	cd "$(DEV)" && $(GPU) cursorfade_train.py $(MODEL)
audit:
	cd "$(DEV)" && $(GPU) cursorfade_audit.py $(MODEL)
verify:
	cd "$(DEV)" && $(CPU) cursorfade_verify.py $(BASE)
eval:
	cd "$(DEV)" && $(EVAL) cursorfade_eval.py $(MODEL) $(FOLLOW)
scores:
	cd "$(DEV)" && $(CPU) cursorfade_scores.py $(BASE)
media:
	cd "$(DEV)" && $(CPU) cursorfade_media.py $(BASE)
run:
	$(MAKE) train
	$(MAKE) verify
	$(MAKE) audit
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) media
