# Task 00463. Continue vm447 through 1M with shortest paths and occasional blocked moves.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00448
VISION ?= $(DATA)/exp_00444
PARENT ?= $(DATA)/exp_00447
OLD ?= $(DATA)/exp_00445
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))" --parent "$(abspath $(PARENT))"
MODEL = $(BASE) --vision "$(abspath $(VISION))"
.PHONY: train test eval verify scores media replay run
train:
	cd "$(DEV)" && $(GPU) mazecursor_train.py $(MODEL)
eval:
	cd "$(DEV)" && $(GPU) mazecursor_eval.py $(MODEL) --old "$(abspath $(OLD))" $(if $(TICK),--tick $(TICK))
scores:
	cd "$(DEV)" && $(CPU) mazecursor_eval.py $(MODEL) --old "$(abspath $(OLD))" --scores
	cd "$(DEV)" && $(CPU) mazecursor_choices.py --out "$(abspath $(OUT))"
verify:
	cd "$(DEV)" && $(CPU) mazecursor_verify.py $(MODEL) --old "$(abspath $(OLD))"
media:
	cd "$(DEV)" && $(CPU) mazecursor_media.py --out "$(abspath $(OUT))"
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_mazecursor*.py tests/test_eight*.py tests/test_movingboard*.py tests/test_salience*.py tests/test_cursorblock*.py tests/test_square*.py
replay:
	cd "$(DEV)" && $(CPU) mazecursor_replay.py $(MODEL) --schedule
	cd "$(DEV)" && $(GPU) mazecursor_replay.py $(MODEL)
run:
	$(MAKE) train
	$(MAKE) curriculum
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) verify
	$(MAKE) media
.PHONY: curriculum
curriculum:
	cd "$(DEV)" && $(CPU) mazecursor_data.py $(BASE)
