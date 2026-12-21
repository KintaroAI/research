# Task 00272. Start with an empty OUT. The three jobs write disjoint files.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00257
TAPE ?= $(DATA)/exp_00196/tapes/discs_s1/frames.npy
VISION ?= $(DATA)/exp_00222
SMALL ?= $(DATA)/exp_00254
DUAL_REPLAY ?= $(DATA)/exp_00251
VISITS ?= $(DATA)/exp_00256
CARD ?= 1
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
PARENTS = --small "$(abspath $(SMALL))" --dual-replay "$(abspath $(DUAL_REPLAY))" --visits "$(abspath $(VISITS))"
ARGS = $(DEST) --vision "$(abspath $(VISION))"
INPUTS = $(ARGS) --tape "$(abspath $(TAPE))" $(PARENTS)
JOBS = Main Early History

.NOTPARALLEL:
.PHONY: test parity run $(JOBS) score tables check media verify restart repeat

test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_recovery_*.py tests/test_revisit_*.py tests/test_balance_*.py tests/test_recall_*.py tests/test_trace_*.py tests/test_cross_*.py tests/test_shift*.py tests/test_held*.py tests/test_folio*.py tests/test_shared_vision.py
parity:
	cd ../dev && set -e && for job in $(JOBS); do $(GPU) recovery_train.py $(INPUTS) --job "$$job" --parity; done
run: $(JOBS)
$(JOBS):
	cd ../dev && $(GPU) recovery_train.py $(INPUTS) --job $@
score:
	cd ../dev && $(GPU) recovery_eval.py $(ARGS)
tables:
	cd ../dev && $(CPU) recovery_scores.py $(DEST) $(PARENTS)
check:
	cd ../dev && $(CPU) recovery_check.py $(INPUTS)
media:
	cd ../dev && $(CPU) recovery_media.py $(DEST)
verify:
	cd ../dev && $(GPU) recovery_eval.py $(ARGS) --verify
restart:
	cd ../dev && $(GPU) recovery_verify.py $(INPUTS)
repeat:
	cd ../dev && set -e && for job in $(JOBS); do $(GPU) recovery_train.py $(INPUTS) --job "$$job" --verify; done
