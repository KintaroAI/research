# Task 00462. Continue online demonstrations, freeze at 500k and predict eight frames.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00447
VISION ?= $(DATA)/exp_00444
PARENT ?= $(DATA)/exp_00445
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))" --parent "$(abspath $(PARENT))"
MODEL = $(BASE) --vision "$(abspath $(VISION))"
.PHONY: train test play eval verify scores media replay run
train:
	cd "$(DEV)" && $(GPU) eightlong_train.py $(MODEL)
play:
	cd "$(DEV)" && $(GPU) eightlong_play.py --out "$(abspath $(OUT))" --vision "$(abspath $(VISION))"
eval:
	cd "$(DEV)" && $(GPU) eightlong_eval.py $(MODEL) $(if $(TICK),--tick $(TICK))
scores:
	cd "$(DEV)" && $(CPU) eightlong_eval.py $(BASE) --scores
	cd "$(DEV)" && $(CPU) eightlong_routes.py $(BASE)
verify:
	cd "$(DEV)" && $(CPU) eightlong_verify.py $(MODEL)
media:
	cd "$(DEV)" && $(CPU) eightlong_media.py $(BASE)
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_eight*.py tests/test_movingboard*.py tests/test_salience*.py tests/test_cursorblock*.py tests/test_square*.py
replay:
	cd "$(DEV)" && $(GPU) eightlong_replay.py $(MODEL)
run:
	$(MAKE) control
	$(MAKE) control-scores
	$(MAKE) train
	$(MAKE) play
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) verify
	$(MAKE) media
.PHONY: control control-scores
control:
	cd "$(DEV)" && $(GPU) eightlong_play.py --out "$(abspath $(OUT))" --vision "$(abspath $(VISION))" --control "$(abspath $(PARENT))"
control-scores:
	cd "$(DEV)" && $(CPU) eightlong_control.py $(BASE)
