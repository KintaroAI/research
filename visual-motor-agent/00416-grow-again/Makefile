# Task 00431. Use an empty OUT. Follow the original PCI device order.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00416
VISION ?= $(DATA)/exp_00222
MILLION ?= $(DATA)/exp_00402
SQUARES ?= $(DATA)/exp_00411
GROWTH ?= $(DATA)/exp_00414
RATES ?= $(DATA)/exp_00415
CARD ?= 1
EVAL_CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
CUDA = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
GPU = $(CUDA) CUDA_VISIBLE_DEVICES=$(CARD) $(TORCH) -Bu
EVAL = $(CUDA) CUDA_VISIBLE_DEVICES=$(EVAL_CARD) $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))" --parent "$(abspath $(SQUARES))" --growth "$(abspath $(GROWTH))" --rates "$(abspath $(RATES))"
MODEL = $(BASE) --vision "$(abspath $(VISION))"
TRAIN = $(MODEL) --million "$(abspath $(MILLION))"
.PHONY: test train verify eval scores motion media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_growagain*.py tests/test_growthrate*.py tests/test_deepgrowth*.py tests/test_square*.py tests/test_cursor*.py tests/test_salience*.py
train:
	cd "$(DEV)" && $(GPU) growagain_train.py $(TRAIN)
verify:
	cd "$(DEV)" && $(GPU) growagain_verify.py $(TRAIN)
eval:
	cd "$(DEV)" && $(EVAL) growagain_eval.py $(MODEL) $(FOLLOW)
scores:
	cd "$(DEV)" && $(CPU) growagain_scores.py $(BASE)
motion:
	cd "$(DEV)" && $(EVAL) growagain_motion.py $(MODEL)
media:
	cd "$(DEV)" && $(CPU) growagain_media.py $(BASE)
run:
	$(MAKE) train
	$(MAKE) verify
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) motion
	$(MAKE) media
