# Task 00274. Run this from an empty OUT, with the archived parent results.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00259
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
TAPE ?= $(DATA)/exp_00196/tapes/discs_s1/frames.npy
SMALL ?= $(DATA)/exp_00254
NONE ?= $(DATA)/exp_00258
RECOVERY ?= $(DATA)/exp_00257
CARD ?= 1
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
INPUTS = $(DEST) --vision "$(abspath $(VISION))"
TAPE_ARG = --tape "$(abspath $(TAPE))"
BASE = --discs "$(abspath $(DISCS))" $(TAPE_ARG)
REFS = --none "$(abspath $(NONE))" --recovery "$(abspath $(RECOVERY))"

.NOTPARALLEL:
.PHONY: test parity run score tables check media restart verify

test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_half_replay_*.py tests/test_no_replay_*.py tests/test_recovery_*.py tests/test_revisit_*.py tests/test_balance_*.py tests/test_recall_*.py tests/test_trace_*.py tests/test_cross_*.py tests/test_shift*.py tests/test_held*.py tests/test_folio*.py tests/test_shared_vision.py
parity:
	cd ../dev && $(GPU) revisit_train.py $(INPUTS) $(BASE) --arm HalfReplay --parity
run:
	cd ../dev && $(GPU) revisit_train.py $(INPUTS) $(BASE) --arm HalfReplay
score:
	cd ../dev && $(GPU) cross_eval.py $(INPUTS) --arm HalfReplay
tables:
	cd ../dev && $(CPU) half_replay_scores.py $(DEST) $(REFS)
check:
	cd ../dev && $(CPU) half_replay_check.py $(INPUTS) $(BASE) --small "$(abspath $(SMALL))" $(REFS)
media:
	cd ../dev && $(CPU) half_replay_media.py $(DEST) $(REFS)
restart:
	cd ../dev && $(GPU) half_replay_verify.py $(INPUTS) $(TAPE_ARG)
verify:
	cd ../dev && $(GPU) cross_eval.py $(INPUTS) --arm HalfReplay --verify
