# Task 00234. Check the archived visual interfaces, then train one shared codec.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00219
CACHE ?= $(OUT)/cache
PREVIOUS ?= $(DATA)/exp_00207
TAPES ?= $(DATA)/exp_00196
SHARED ?= $(DATA)/exp_00186
CORPUS ?= $(DATA)/exp_00219/src/input.txt
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CARD ?= 1
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST := $(abspath $(OUT))
FILES = --previous "$(abspath $(PREVIOUS))" --out "$(DEST)"
VIDEO = $(FILES) --tapes "$(abspath $(TAPES))" --corpus "$(abspath $(CORPUS))"
.PHONY: test preflight prepare parity train score media
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_printed*.py

preflight:
	mkdir -p "$(DEST)/videos"
	cd ../dev && $(CPU) printed_check.py $(FILES) --corpus "$(abspath $(CORPUS))"
	cd ../dev && $(CPU) printed_shared.py --shared "$(abspath $(SHARED))" --corpus "$(abspath $(CORPUS))" > "$(DEST)/shared.json"
	cd ../dev && $(CPU) printed_media.py $(VIDEO)

prepare:
	cd ../dev && $(CPU) printed_train.py prepare --cache "$(abspath $(CACHE))" --tapes "$(abspath $(TAPES))" --corpus "$(abspath $(CORPUS))"

parity:
	cd ../dev && $(GPU) printed_train.py parity

train:
	cd ../dev && $(GPU) printed_train.py train --cache "$(abspath $(CACHE))" --out "$(DEST)"

score:
	cd ../dev && $(CPU) printed_objects.py $(FILES) --shared "$(abspath $(SHARED))"
	cd ../dev && $(CPU) printed_scores.py --out "$(DEST)" --corpus "$(abspath $(CORPUS))"

media:
	mkdir -p "$(DEST)/videos"
	cd ../dev && $(CPU) printed_media.py $(VIDEO) --learned

WARM ?= $(DATA)/exp_00218/Warm_s1
.PHONY: squares
squares:
	cd ../dev && $(CPU) printed_squares.py --previous "$(abspath $(PREVIOUS))" \
	  --warm "$(abspath $(WARM))" --out "$(DEST)/preflight/squares"
