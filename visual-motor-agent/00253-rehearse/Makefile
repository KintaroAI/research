# Task 00268. Run from an empty OUT with the archived parent experiments.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00253
TAPE ?= $(DATA)/exp_00196/tapes/discs_s1/frames.npy
VISION ?= $(DATA)/exp_00222
REPLAY ?= $(DATA)/exp_00246
CONSOLIDATE ?= $(DATA)/exp_00247
QUARTER ?= $(DATA)/exp_00249
THIRD ?= $(DATA)/exp_00250
DUAL_REPLAY ?= $(DATA)/exp_00251
LONG ?= $(DATA)/exp_00252
DISCS ?= $(DATA)/exp_00241
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
ARGS = $(DEST) --vision "$(abspath $(VISION))"
BASE = --discs "$(abspath $(DISCS))" --dual-replay "$(abspath $(DUAL_REPLAY))"
INPUTS = $(ARGS) --tape "$(abspath $(TAPE))" $(BASE)
REFS = --replay "$(abspath $(REPLAY))" --consolidate "$(abspath $(CONSOLIDATE))" --quarter "$(abspath $(QUARTER))" --third "$(abspath $(THIRD))" --long "$(abspath $(LONG))"
ARMS = Practice Gentle Split
.NOTPARALLEL: run

.PHONY: test parity run $(ARMS) score tables check media verify
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_revisit_*.py tests/test_balance_*.py tests/test_recall_*.py tests/test_trace_*.py tests/test_cross_*.py tests/test_shift*.py tests/test_held*.py tests/test_folio*.py tests/test_shared_vision.py
parity:
	cd ../dev && set -e && for arm in $(filter-out VisitSlow,$(ARMS)); do $(GPU) revisit_train.py $(INPUTS) --arm "$$arm" --parity; done
run: $(ARMS)
$(ARMS):
	cd ../dev && $(GPU) revisit_train.py $(INPUTS) --arm $@
score:
	cd ../dev && set -e && for arm in $(ARMS); do $(GPU) cross_eval.py $(ARGS) --arm "$$arm"; done
tables:
	cd ../dev && $(CPU) revisit_scores.py $(DEST) $(BASE) $(REFS)
check:
	cd ../dev && $(CPU) revisit_check.py $(INPUTS) $(REFS)
media:
	cd ../dev && $(CPU) revisit_media.py $(DEST) $(BASE) $(REFS)
	cd ../dev && $(CPU) revisit_plot.py $(DEST) $(BASE) $(REFS)
verify:
	cd ../dev && set -e && for arm in $(ARMS); do $(GPU) cross_eval.py $(ARGS) --arm "$$arm" --verify; done
