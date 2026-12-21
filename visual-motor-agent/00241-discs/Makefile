# Tasks 00255 and 00256. Train and score from a fresh output directory.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00241
TAPE ?= $(DATA)/exp_00196/tapes/discs_s1/frames.npy
VISION ?= $(DATA)/exp_00222
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
ARGS = $(DEST) --vision "$(abspath $(VISION))"
TRAIN = $(ARGS) --other Discs --tape "$(abspath $(TAPE))"

.PHONY: test parity run solo mixed score tables check media verify

test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_cross_*.py tests/test_shift*.py tests/test_held*.py tests/test_folio*.py tests/test_shared_vision.py

parity:
	cd ../dev && $(GPU) shift_train.py $(ARGS) --mode Pixels --parity

run: solo mixed
solo:
	cd ../dev && $(GPU) cross_train.py $(TRAIN) --arm Solo
mixed:
	cd ../dev && $(GPU) cross_train.py $(TRAIN) --arm Run

score:
	cd ../dev && $(GPU) cross_eval.py $(ARGS)
verify:
	cd ../dev && $(GPU) cross_eval.py $(ARGS) --verify
tables:
	cd ../dev && $(CPU) cross_scores.py $(DEST)
check:
	cd ../dev && $(CPU) cross_check.py $(TRAIN)
media:
	cd ../dev && $(CPU) cross_media.py $(DEST)
