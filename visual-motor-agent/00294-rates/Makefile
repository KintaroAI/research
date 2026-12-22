# Task 00309. Use an empty output directory.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00294
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
PARENT ?= $(DATA)/exp_00287
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
MODEL = --vision "$(abspath $(VISION))" --discs "$(abspath $(DISCS))"
ARMS = Triple Ten

.PHONY: test parity train $(ARMS) eval scores check media run
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_rates*.py tests/test_vectors_*.py tests/test_assignment_*.py tests/test_suffix_*.py tests/test_joint_*.py tests/test_cross_*.py tests/test_shared_vision.py
parity:
	cd ../dev && set -e && for arm in $(ARMS); do $(GPU) rates.py $(DEST) $(MODEL) --arm "$$arm" --action parity; done
train: $(ARMS)
$(ARMS):
	cd ../dev && $(GPU) rates.py --action train $(DEST) $(MODEL) --arm $@
eval:
	cd ../dev && set -e && for arm in $(ARMS); do $(GPU) rates.py $(DEST) $(MODEL) --arm "$$arm" --action eval; done
scores:
	cd ../dev && set -e && for arm in $(ARMS); do $(CPU) rates.py $(DEST) $(MODEL) --arm "$$arm" --action score; done
check:
	cd ../dev && $(CPU) rates_check.py $(MODEL) $(DEST) --parent "$(abspath $(PARENT))"
media:
	cd ../dev && $(CPU) rates_media.py $(DEST) --parent "$(abspath $(PARENT))"
run:
	$(MAKE) parity
	$(MAKE) -j2 train
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) check
	$(MAKE) media
