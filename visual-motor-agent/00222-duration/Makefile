# Task 00237. Continue the exact shared-vision trajectory to 80k steps.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00222
CACHE ?= $(OUT)/cache
VISION ?= $(DATA)/exp_00219
WIDTH ?= $(DATA)/exp_00221
TAPES ?= $(DATA)/exp_00196
SHARED ?= $(DATA)/exp_00186
CORPUS ?= $(VISION)/src/input.txt
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CARD ?= 1
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST := $(abspath $(OUT))
TRAIN = --out "$(DEST)" --vision "$(abspath $(VISION))"
TAPE = --tapes "$(abspath $(TAPES))" --corpus "$(abspath $(CORPUS))"
EVAL = $(TRAIN) --corpus "$(abspath $(CORPUS))" --shared "$(abspath $(SHARED))" --width "$(abspath $(WIDTH))"
.PHONY: test prepare parity train score check media

test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_printed*.py tests/test_width*.py tests/test_duration*.py tests/test_shared_vision.py

prepare:
	cd ../dev && $(CPU) printed_train.py prepare $(TAPE) --cache "$(abspath $(CACHE))"

parity:
	cd ../dev && $(GPU) printed_train.py parity

train:
	cd ../dev && $(GPU) duration_train.py $(TRAIN) --cache "$(abspath $(CACHE))"

score:
	cd ../dev && $(CPU) duration_eval.py $(EVAL)

check:
	cd ../dev && $(CPU) duration_check.py $(EVAL) --cache "$(abspath $(CACHE))"

media:
	cd ../dev && $(CPU) duration_media.py --out "$(DEST)" $(TAPE)
