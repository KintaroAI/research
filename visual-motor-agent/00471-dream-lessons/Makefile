# Task 00486. Online learning from short imagined routes.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00471
PREVIOUS ?= $(DATA)/exp_00464
CONTROL ?= $(DATA)/exp_00463
FIRST ?= $(DATA)/exp_00452
PARENT ?= $(DATA)/exp_00453
VISION ?= $(DATA)/exp_00451
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
REFERENCE ?= $(DATA)/exp_00465
BASE = --previous "$(abspath $(PREVIOUS))" --reference "$(abspath $(REFERENCE))" --out "$(abspath $(OUT))"
MODEL = $(BASE) --vision "$(abspath $(VISION))"
SOURCE = $(MODEL) --control "$(abspath $(CONTROL))" --parent "$(abspath $(PARENT))" --first "$(abspath $(FIRST))"
.PHONY: test play eval scores verify media replay run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_dreamlesson*.py tests/test_longmentor*.py tests/test_mazementor*.py tests/test_livemaze*.py tests/test_paired*.py tests/test_wallpair*.py tests/test_mazecursor*.py tests/test_salience*.py tests/test_midream*.py
play:
	cd "$(DEV)" && $(GPU) dreamlesson.py play $(SOURCE)
eval:
	cd "$(DEV)" && $(GPU) dreamlesson.py eval $(MODEL)
scores:
	cd "$(DEV)" && $(CPU) dreamlesson_scores.py $(BASE)
verify:
	cd "$(DEV)" && $(CPU) dreamlesson_verify.py $(MODEL)
media:
	cd "$(DEV)" && $(CPU) dreamlesson_media.py $(BASE)
replay:
	cd "$(DEV)" && $(GPU) dreamlesson_replay.py $(MODEL)
run:
	$(MAKE) play
	$(MAKE) replay
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) verify
	$(MAKE) media
