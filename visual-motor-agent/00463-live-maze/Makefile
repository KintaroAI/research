# Task 00478. Online learning from the paired cursor's own maze play.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00463
FIRST ?= $(DATA)/exp_00452
PARENT ?= $(DATA)/exp_00453
VISION ?= $(DATA)/exp_00451
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))"
MODEL = $(BASE) --vision "$(abspath $(VISION))"
SOURCE = $(MODEL) --parent "$(abspath $(PARENT))" --first "$(abspath $(FIRST))"
.PHONY: test play eval scores verify media gallery replay run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_livemaze*.py tests/test_paired*.py tests/test_wallpair*.py tests/test_mazecursor*.py tests/test_salience*.py
play:
	cd "$(DEV)" && $(GPU) livemaze.py play $(SOURCE)
eval:
	cd "$(DEV)" && $(GPU) livemaze.py eval $(MODEL)
scores:
	cd "$(DEV)" && $(CPU) livemaze_scores.py $(BASE)
verify:
	cd "$(DEV)" && $(CPU) livemaze_verify.py verify $(SOURCE)
replay:
	cd "$(DEV)" && $(GPU) livemaze_verify.py replay $(SOURCE)
media:
	cd "$(DEV)" && $(CPU) livemaze_media.py $(BASE)
gallery:
	cd "$(DEV)" && $(CPU) livemaze_gallery.py $(BASE)
run:
	$(MAKE) play
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) verify
	$(MAKE) media
	$(MAKE) gallery
