# Task 00333. Continue vm-00317 Steady in a fresh OUT.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00318
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
PARENT ?= $(DATA)/exp_00290
CAL ?= $(DATA)/exp_00300
START ?= $(DATA)/exp_00317
CARD ?= 1
WORKERS ?= 32
SCORE_WORKERS ?= 8
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
MODEL = $(DEST) --vision "$(abspath $(VISION))" --discs "$(abspath $(DISCS))"
SOURCE = --parent "$(abspath $(PARENT))" --cal "$(abspath $(CAL))" --start "$(abspath $(START))"

.PHONY: test inputs route train eval scores check media run
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_competition*.py tests/test_absence*.py tests/test_second_stream*.py tests/test_steady*.py tests/test_selective*.py tests/test_ongoing*.py tests/test_entry*.py tests/test_probation*.py tests/test_transition*.py tests/test_packed*.py tests/test_writer*.py tests/test_shared_vision.py
inputs:
	cd ../dev && $(CPU) competition_inputs.py $(MODEL) --start "$(abspath $(START))" --workers $(WORKERS)
route:
	cd ../dev && $(CPU) competition_route.py $(DEST) --vision "$(abspath $(VISION))" $(SOURCE)
train:
	cd ../dev && $(GPU) competition_train.py $(MODEL) --start "$(abspath $(START))"
eval:
	cd ../dev && $(GPU) competition_eval.py $(MODEL) --only eval
scores:
	cd ../dev && $(CPU) competition_eval.py $(MODEL) --only score --workers $(SCORE_WORKERS)
check:
	cd ../dev && $(GPU) competition_check.py $(MODEL) $(SOURCE) --replay --workers $(SCORE_WORKERS)
media:
	cd ../dev && $(CPU) competition_media.py $(DEST)
run:
	$(MAKE) inputs
	$(MAKE) route
	$(MAKE) train
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) check
	$(MAKE) media
