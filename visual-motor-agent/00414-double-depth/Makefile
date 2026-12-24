# Task 00429. Use an empty OUT and the original training and test cards.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00414
VISION ?= $(DATA)/exp_00222
MILLION ?= $(DATA)/exp_00402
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
TRAIN = $(MODEL) --million "$(abspath $(MILLION))"
.PHONY: test train verify eval scores motion media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_deepgrowth*.py tests/test_square*.py tests/test_cursor*.py tests/test_salience*.py
train:
	cd "$(DEV)" && $(GPU) deepgrowth_train.py $(TRAIN)
verify:
	cd "$(DEV)" && $(GPU) deepgrowth_verify.py $(TRAIN)
eval:
	cd "$(DEV)" && $(EVAL) deepgrowth_eval.py $(MODEL) $(FOLLOW)
scores:
	cd "$(DEV)" && $(CPU) deepgrowth_scores.py $(BASE)
motion:
	cd "$(DEV)" && $(EVAL) deepgrowth_motion.py $(MODEL)
media:
	cd "$(DEV)" && $(CPU) deepgrowth_media.py $(BASE)
run:
	$(MAKE) train
	$(MAKE) verify
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) motion
	$(MAKE) media
