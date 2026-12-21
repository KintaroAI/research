# Task 00258. Run from an empty OUT with the archived parent experiments.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00243
TAPE ?= $(OUT)/tapes/discs_s1/frames.npy
VISION ?= $(DATA)/exp_00222
LETTERS ?= $(DATA)/exp_00240
DISCS ?= $(DATA)/exp_00241
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
ARGS = $(DEST) --vision "$(abspath $(VISION))"
INPUTS = $(ARGS) --tape "$(abspath $(TAPE))" --letters "$(abspath $(LETTERS))" --discs "$(abspath $(DISCS))"
ARMS = Reverse

.PHONY: test parity run $(ARMS) score tables check media verify
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_recall_*.py tests/test_cross_*.py tests/test_shift*.py tests/test_held*.py tests/test_folio*.py tests/test_shared_vision.py
parity:
	cd ../dev && $(GPU) shift_train.py $(ARGS) --mode Pixels --parity
run: $(ARMS)
$(ARMS):
	cd ../dev && $(GPU) recall_train.py $(INPUTS) --arm $@
score:
	cd ../dev && set -e && for arm in $(ARMS); do $(GPU) cross_eval.py $(ARGS) --arm "$$arm"; done
tables:
	cd ../dev && $(CPU) recall_scores.py $(DEST)
check:
	cd ../dev && $(CPU) recall_check.py $(INPUTS)
media:
	cd ../dev && $(CPU) recall_media.py $(DEST)
verify:
	cd ../dev && set -e && for arm in $(ARMS); do $(GPU) cross_eval.py $(ARGS) --arm "$$arm" --verify; done

.PHONY: tape
tape:
	cd ../dev && $(CPU) cadence_tape.py $(DEST) --domain discs --seed 1 --length 720000
