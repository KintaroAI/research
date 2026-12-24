# Task 00430. Use an empty OUT. Follow the original PCI device order.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00415
VISION ?= $(DATA)/exp_00222
MILLION ?= $(DATA)/exp_00402
SQUARES ?= $(DATA)/exp_00411
GROWTH ?= $(DATA)/exp_00414
CARD ?= 1
EVAL_CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
CUDA = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
GPU = $(CUDA) CUDA_VISIBLE_DEVICES=$(CARD) $(TORCH) -Bu
EVAL = $(CUDA) CUDA_VISIBLE_DEVICES=$(EVAL_CARD) $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))" --parent "$(abspath $(SQUARES))" --growth "$(abspath $(GROWTH))"
MODEL = $(BASE) --vision "$(abspath $(VISION))"
TRAIN = $(MODEL) --million "$(abspath $(MILLION))"
.PHONY: test train train1 train0 verify verify0 verify1 eval scores motion media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_growthrate*.py tests/test_deepgrowth*.py tests/test_square*.py tests/test_cursor*.py tests/test_salience*.py
train0:
	cd "$(DEV)" && $(EVAL) growthrate_train.py $(TRAIN) --arm Tenth
train1:
	cd "$(DEV)" && $(GPU) growthrate_train.py $(TRAIN) --arm Frozen Hundredth
train:
	$(MAKE) -j2 train0 train1
verify0:
	cd "$(DEV)" && $(EVAL) growthrate_verify.py $(TRAIN) --arm Tenth
verify1:
	cd "$(DEV)" && for a in Frozen Hundredth; do $(GPU) growthrate_verify.py $(TRAIN) --arm $$a || exit 1; done
verify:
	$(MAKE) -j2 verify0 verify1
eval:
	cd "$(DEV)" && $(EVAL) growthrate_eval.py $(MODEL) $(FOLLOW)
scores:
	cd "$(DEV)" && $(CPU) growthrate_scores.py $(BASE)
motion:
	cd "$(DEV)" && $(EVAL) growthrate_motion.py $(MODEL)
media:
	cd "$(DEV)" && $(CPU) growthrate_media.py $(BASE)
run:
	$(MAKE) train
	$(MAKE) verify
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) motion
	$(MAKE) media
