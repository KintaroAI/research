# Task 00263. Run from an empty OUT with the archived parent experiments.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00248
TAPE ?= $(DATA)/exp_00196/tapes/discs_s1/frames.npy
VISION ?= $(DATA)/exp_00222
RECALL ?= $(DATA)/exp_00242
SPACING ?= $(DATA)/exp_00244
DISCS ?= $(DATA)/exp_00241
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
ARGS = $(DEST) --vision "$(abspath $(VISION))"
INPUTS = $(ARGS) --tape "$(abspath $(TAPE))" --discs "$(abspath $(DISCS))"
REFS = --recall "$(abspath $(RECALL))" --spacing "$(abspath $(SPACING))"
ARMS = Main Back500 Back750 Back1000
.NOTPARALLEL: run

.PHONY: test parity run $(ARMS) score tables check media verify
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_recall_*.py tests/test_trace_*.py tests/test_cross_*.py tests/test_shift*.py tests/test_held*.py tests/test_folio*.py tests/test_shared_vision.py
parity:
	cd ../dev && $(GPU) shift_train.py $(ARGS) --mode Pixels --parity
run: $(ARMS)
$(ARMS):
	cd ../dev && $(GPU) trace_train.py $(INPUTS) --arm $@
score:
	cd ../dev && set -e && for arm in $(ARMS); do $(GPU) cross_eval.py $(ARGS) --arm "$$arm"; done
tables:
	cd ../dev && $(CPU) trace_scores.py $(DEST) --discs "$(abspath $(DISCS))" $(REFS)
check:
	cd ../dev && $(CPU) trace_check.py $(INPUTS) $(REFS)
media:
	cd ../dev && $(CPU) trace_media.py $(DEST)
verify:
	cd ../dev && set -e && for arm in $(ARMS); do $(GPU) cross_eval.py $(ARGS) --arm "$$arm" --verify; done
