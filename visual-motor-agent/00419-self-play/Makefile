# Task 00434. Use an empty OUT and PCI bus device order.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00419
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
ARM = --out "$(abspath $(OUT))/$(MODE)" --parent "$(abspath $(SQUARES))" --mode $(MODE)
MODEL = $(ARM) --vision "$(abspath $(VISION))"
.PHONY: test train verify eval scores media run train-Raw train-Lit eval-Raw eval-Lit verify-Raw verify-Lit scores-Raw scores-Lit
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_selfplay*.py tests/test_cursor*.py tests/test_square*.py tests/test_salience*.py
train-Raw eval-Raw verify-Raw scores-Raw: MODE=Raw
train-Lit eval-Lit verify-Lit scores-Lit: MODE=Lit
train-Raw train-Lit:
	cd "$(DEV)" && $(GPU) selfplay_train.py $(MODEL)
verify-Raw verify-Lit:
	cd "$(DEV)" && $(GPU) selfplay_verify.py $(MODEL)
eval-Raw eval-Lit:
	cd "$(DEV)" && $(EVAL) selfplay_eval.py $(MODEL) $(FOLLOW)
scores-Raw scores-Lit:
	cd "$(DEV)" && $(CPU) selfplay_scores.py $(ARM)
train: train-Raw train-Lit
verify: verify-Raw verify-Lit
eval: eval-Raw eval-Lit
scores: scores-Raw scores-Lit
media:
	cd "$(DEV)" && $(CPU) selfplay_media.py $(BASE)
run:
	$(MAKE) -j2 train
	$(MAKE) verify
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) media
