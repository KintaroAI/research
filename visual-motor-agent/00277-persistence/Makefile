# Task 00292. Frozen candidates, new open-set presentation and controller.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00277
REFERENCE ?= $(DATA)/exp_00276
PYTHON ?= ./venv/bin/python
WORKERS ?= 12
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
DEST = --out "$(abspath $(OUT))"
REF = --reference "$(abspath $(REFERENCE))"

.NOTPARALLEL:
.PHONY: test data paths scores check media run
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_persistence_*.py tests/test_draws_*.py tests/test_three_*.py tests/test_band_*.py tests/test_confirm_model.py
data:
	cd ../dev && $(CPU) persistence_data.py $(DEST) $(REF)
paths:
	cd ../dev && $(CPU) persistence_run.py $(DEST) --workers $(WORKERS)
scores:
	cd ../dev && $(CPU) persistence_scores.py $(DEST)
check:
	cd ../dev && $(CPU) persistence_check.py $(DEST)
media:
	cd ../dev && $(CPU) persistence_media.py $(DEST) $(REF)
run: data paths scores check media
