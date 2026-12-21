# Predict a rotation of sixteen letters after seven ticks.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00229
VISION ?= $(DATA)/exp_00222
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CARD ?= 1
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
ARGS = $(DEST) --vision "$(abspath $(VISION))"
NAME = Every 500 ticks
DIRECTIONS = RLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRLRL
SAVES = 0,23500,24000,47500,48000,71500,72000,95500,96000
PLAN = --directions $(DIRECTIONS) --saves $(SAVES)
.PHONY: test parity run score tables check media verify

test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_switch*.py tests/test_shift*.py tests/test_held*.py tests/test_folio*.py tests/test_shared_vision.py

parity:
	cd ../dev && $(GPU) shift_train.py $(ARGS) --mode Pixels --parity

run:
	cd ../dev && $(GPU) switch_train.py $(ARGS) $(PLAN) --name "$(NAME)"

score:
	cd ../dev && $(GPU) shift_eval.py $(ARGS)

verify:
	cd ../dev && $(GPU) shift_eval.py $(ARGS) --verify

tables:
	cd ../dev && $(CPU) switch_scores.py $(DEST)

check:
	cd ../dev && $(CPU) switch_check.py $(ARGS) $(PLAN)

media:
	cd ../dev && $(CPU) switch_media.py $(DEST)
