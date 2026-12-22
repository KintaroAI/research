# Task 00293. Frozen candidates and prior controller histories.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00278
REFERENCE ?= $(DATA)/exp_00276
PRIOR ?= $(DATA)/exp_00277
PYTHON ?= ./venv/bin/python
WORKERS ?= 16
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
DEST = --out "$(abspath $(OUT))"
REF = --reference "$(abspath $(REFERENCE))"

.NOTPARALLEL:
.PHONY: test paths scores check media run
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_provisional_*.py tests/test_persistence_*.py tests/test_draws_run.py tests/test_band_model.py tests/test_confirm_model.py
paths:
	cd ../dev && $(CPU) provisional_run.py $(DEST) $(REF) --prior "$(abspath $(PRIOR))" --workers $(WORKERS)
scores:
	cd ../dev && $(CPU) provisional_scores.py $(DEST)
check:
	cd ../dev && $(CPU) provisional_check.py $(DEST)
media:
	cd ../dev && $(CPU) provisional_media.py $(DEST) $(REF)
run: paths scores check media
