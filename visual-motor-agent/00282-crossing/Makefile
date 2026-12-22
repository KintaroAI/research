# Task 00297. CPU only. Use a new OUT and the three parent archives.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00282
VISION ?= $(DATA)/exp_00222
SOURCE ?= $(DATA)/exp_00250
PARENT ?= $(DATA)/exp_00279
PYTHON ?= ./venv/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
DEST = --out "$(abspath $(OUT))"
MODEL = $(DEST) --vision "$(abspath $(VISION))" --source "$(abspath $(SOURCE))"

.NOTPARALLEL:
.PHONY: test cache stream check media run
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_crossing_*.py tests/test_suffix_*.py tests/test_provisional_*.py tests/test_persistence_*.py tests/test_cross_*.py
cache:
	cd ../dev && $(CPU) crossing_cache.py $(MODEL)
stream:
	cd ../dev && $(CPU) crossing_run.py $(DEST)
check:
	cd ../dev && $(CPU) crossing_check.py $(MODEL) --parent "$(abspath $(PARENT))"
media:
	cd ../dev && $(CPU) crossing_media.py $(DEST)
run: cache stream check media
