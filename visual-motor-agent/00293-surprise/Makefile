# Task 00308. Use an empty OUT and the two source archives.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00293
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
TAPE ?= $(OUT)/tapes/discs_s2/frames.npy
CARD ?= 1
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
INPUTS = $(DEST) --vision "$(abspath $(VISION))" --tape "$(abspath $(TAPE))"
ARMS = Near Surprise

.PHONY: test tape inputs train $(ARMS) eval scores check media run
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_surprise_*.py tests/test_writer_*.py tests/test_assignment_*.py tests/test_cross_*.py tests/test_shared_vision.py
tape:
	cd ../dev && $(CPU) cadence_tape.py $(DEST) --domain discs --seed 2 --length 300000
inputs:
	cd ../dev && $(CPU) surprise_train.py $(INPUTS)
train: $(ARMS)
$(ARMS):
	cd ../dev && $(GPU) surprise_train.py $(INPUTS) --discs "$(abspath $(DISCS))" --arm $@
eval:
	cd ../dev && set -e && for arm in $(ARMS); do $(GPU) surprise_eval.py $(DEST) --vision "$(abspath $(VISION))" --arm "$$arm" --only eval; done
scores:
	cd ../dev && set -e && for arm in $(ARMS); do $(CPU) surprise_eval.py $(DEST) --arm "$$arm" --only score --workers 8; done
check:
	cd ../dev && $(GPU) surprise_check.py $(INPUTS) --discs "$(abspath $(DISCS))"
media:
	cd ../dev && $(CPU) surprise_media.py $(DEST)
run:
	$(MAKE) tape
	$(MAKE) inputs
	$(MAKE) -j2 train
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) check
	$(MAKE) media
