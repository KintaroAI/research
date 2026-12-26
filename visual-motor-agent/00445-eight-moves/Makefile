# Task 00460. One prediction of eight full cursor frames per decision.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00445
VISION ?= $(DATA)/exp_00444
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))"
MODEL = $(BASE) --vision "$(abspath $(VISION))"
.PHONY: test demo play eval verify scores media run replay
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_eight*.py tests/test_movingboard*.py tests/test_salience*.py tests/test_cursorblock*.py tests/test_square*.py
demo play:
	cd "$(DEV)" && $(GPU) eight_train.py $@ $(MODEL)
eval:
	cd "$(DEV)" && $(GPU) eight_eval.py $(MODEL)
verify:
	cd "$(DEV)" && $(CPU) eight_verify.py $(MODEL)
scores:
	cd "$(DEV)" && $(CPU) eight_eval.py $(BASE) --scores
	cd "$(DEV)" && $(CPU) eight_live.py $(BASE)
media:
	cd "$(DEV)" && $(CPU) eight_media.py $(BASE)
run:
	$(MAKE) demo
	$(MAKE) play
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) verify
	$(MAKE) media
replay:
	cd "$(DEV)" && $(GPU) eight_replay.py $(MODEL)
