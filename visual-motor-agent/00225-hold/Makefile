# Task 00240. Hold each page for seven ticks, compare its first unseen successor.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00225
VISION ?= $(DATA)/exp_00222
PREVIOUS ?= $(DATA)/exp_00224
CORPUS ?= $(DATA)/exp_00219/src/input.txt
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CARD ?= 1
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
ARGS = --out "$(abspath $(OUT))" --corpus "$(abspath $(CORPUS))"
TRAIN = $(ARGS) --vision "$(abspath $(VISION))"
COMPARE = $(ARGS) --previous "$(abspath $(PREVIOUS))"
.PHONY: test parity run optics score verify optical-tables tables check media

test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_held*.py tests/test_folio*.py tests/test_shared_vision.py tests/test_printed*.py

parity:
	cd ../dev && $(GPU) folio_train.py $(TRAIN) --arm Hold7 --parity

run:
	cd ../dev && $(GPU) folio_train.py $(TRAIN) --arm Hold7

optics:
	cd ../dev && $(GPU) held_eval.py $(TRAIN) --optical-only

score:
	cd ../dev && $(GPU) held_eval.py $(TRAIN)

verify:
	cd ../dev && $(GPU) held_eval.py $(TRAIN) --verify

optical-tables:
	cd ../dev && $(CPU) held_scores.py $(COMPARE) --optical-only
	cd ../dev && $(CPU) held_check.py $(COMPARE) --vision "$(abspath $(VISION))" --optical-only

tables:
	cd ../dev && $(CPU) held_scores.py $(COMPARE)

check:
	cd ../dev && $(CPU) held_check.py $(COMPARE) --vision "$(abspath $(VISION))"

media:
	cd ../dev && $(CPU) held_media.py $(COMPARE)
