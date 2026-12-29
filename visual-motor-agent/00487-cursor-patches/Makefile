# Task 00502. The same held histories through lossless visual patch transport.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
SOURCE ?= $(firstword $(wildcard $(DATA)/exp_00486/source.npz $(DATA)/exp_00486/out/source.npz))
OUT ?= $(DATA)/exp_00487
PYTHON ?= ./venv/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
ARGS = --out "$(abspath $(OUT))" --source "$(abspath $(SOURCE))"
.PHONY: test preflight eval verify media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_cursor_patches.py tests/test_cursor_memory.py tests/test_pairedvision*.py tests/test_mazecursor*.py
preflight:
	cd "$(DEV)" && $(CPU) cursor_patches.py preflight $(ARGS)
	cd "$(DEV)" && $(CPU) cursor_patches_verify.py preflight $(ARGS)
eval:
	cd "$(DEV)" && $(CPU) cursor_patches.py eval $(ARGS)
verify:
	cd "$(DEV)" && $(CPU) cursor_patches_verify.py verify $(ARGS)
media:
	cd "$(DEV)" && $(CPU) cursor_patches_media.py $(ARGS)
run:
	$(MAKE) eval
	$(MAKE) verify
	$(MAKE) media
