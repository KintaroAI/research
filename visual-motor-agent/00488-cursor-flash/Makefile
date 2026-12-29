# Task 00503. Cursor memory with irrelevant flashes.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
SOURCE ?= $(firstword $(wildcard $(DATA)/exp_00486/source.npz $(DATA)/exp_00486/out/source.npz))
OUT ?= $(DATA)/exp_00488
PYTHON ?= ./venv/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
ARGS = --out "$(abspath $(OUT))" --source "$(abspath $(SOURCE))"
.PHONY: test preflight eval verify media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_cursor_flash.py tests/test_cursor_patches.py tests/test_cursor_memory.py tests/test_pairedvision*.py tests/test_mazecursor*.py
preflight:
	cd "$(DEV)" && $(CPU) cursor_flash.py preflight $(ARGS)
	cd "$(DEV)" && $(CPU) cursor_flash_verify.py preflight $(ARGS)
eval:
	cd "$(DEV)" && $(CPU) cursor_flash.py eval $(ARGS)
verify:
	cd "$(DEV)" && $(CPU) cursor_flash_verify.py verify $(ARGS)
media:
	cd "$(DEV)" && $(CPU) cursor_flash_media.py $(ARGS)
run:
	$(MAKE) eval
	$(MAKE) verify
	$(MAKE) media
