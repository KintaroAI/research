# Task 00236. Shared clips, equal training budgets, four visual widths.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00221
CACHE ?= $(OUT)/cache
VISION ?= $(DATA)/exp_00219
PREVIOUS ?= $(DATA)/exp_00207
TAPES ?= $(DATA)/exp_00196
SHARED ?= $(DATA)/exp_00186
CORPUS ?= $(VISION)/src/input.txt
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CARD ?= 1
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST := $(abspath $(OUT))
COMMON = --out "$(DEST)" --vision "$(abspath $(VISION))"
TRAIN = $(COMMON) --cache "$(abspath $(CACHE))"
FILES = $(COMMON) --corpus "$(abspath $(CORPUS))" --previous "$(abspath $(PREVIOUS))"
EVAL = $(FILES) --shared "$(abspath $(SHARED))"
.PHONY: test prepare parity run score check media

test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_printed*.py tests/test_width*.py

prepare:
	cd ../dev && $(CPU) printed_train.py prepare --tapes "$(abspath $(TAPES))" --cache "$(abspath $(CACHE))" --corpus "$(abspath $(CORPUS))"

parity:
	cd ../dev && $(GPU) width_train.py $(TRAIN) --width 64

run:
	cd ../dev && set -e; for width in 32 128 16; do $(GPU) width_train.py $(TRAIN) --width $$width; done

score:
	cd ../dev && $(CPU) width_eval.py $(EVAL)

check:
	cd ../dev && $(CPU) width_check.py $(EVAL) --cache "$(abspath $(CACHE))"

media:
	cd ../dev && $(CPU) width_media.py $(FILES) --tapes "$(abspath $(TAPES))"

.PHONY: detail
detail:
	cd ../dev && $(CPU) width_detail.py $(COMMON) --corpus "$(abspath $(CORPUS))" --tapes "$(abspath $(TAPES))"

.PHONY: history
history:
	cd ../dev && $(CPU) width_history.py $(EVAL)

.PHONY: motion
motion:
	cd ../dev && $(CPU) width_motion.py $(COMMON) --shared "$(abspath $(SHARED))"

.PHONY: split projection
split:
	cd ../dev && $(CPU) width_split.py $(COMMON) --shared "$(abspath $(SHARED))" --corpus "$(abspath $(CORPUS))" --width "$(DEST)/width.json"

projection:
	cd ../dev && $(CPU) width_projection.py $(COMMON) --shared "$(abspath $(SHARED))"

.PHONY: gallery
gallery:
	cd ../dev && $(CPU) width_gallery.py --out "$(DEST)" --example ../00219-print/images/example.png
