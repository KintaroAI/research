# Task 00317. Run in an empty OUT using the archived inputs.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00302
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
TAPE ?= $(DATA)/exp_00293/tapes/discs_s2/frames.npy
PRIOR ?= $(DATA)/exp_00293
CARD ?= 1
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
INPUTS = $(DEST) --vision "$(abspath $(VISION))" --discs "$(abspath $(DISCS))" --tape "$(abspath $(TAPE))"
ARMS = Three Quarter Half

.PHONY: test train $(ARMS) eval scores check media run
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_reorder_*.py tests/test_surprise_*.py tests/test_assignment_*.py tests/test_suffix_*.py tests/test_joint_*.py tests/test_cross_*.py tests/test_shared_vision.py
train: $(ARMS)
$(ARMS):
	cd ../dev && $(GPU) reorder_train.py $(INPUTS) --arm $@
eval:
	cd ../dev && set -e && for arm in $(ARMS); do $(GPU) reorder_eval.py $(DEST) --vision "$(abspath $(VISION))" --arm "$$arm" --only eval; done
scores:
	cd ../dev && set -e && for arm in $(ARMS); do $(CPU) reorder_eval.py $(DEST) --arm "$$arm" --only score --workers 8; done
check:
	cd ../dev && $(GPU) reorder_check.py $(INPUTS) --prior "$(abspath $(PRIOR))"
media:
	cd ../dev && $(CPU) reorder_media.py $(DEST) --prior "$(abspath $(PRIOR))"
run:
	$(MAKE) -j3 train
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) check
	$(MAKE) media
