# Task 00312. Run in an empty OUT.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00297
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
PARENT ?= $(DATA)/exp_00290
FULL ?= $(DATA)/exp_00291
RATES ?= $(DATA)/exp_00294
CARD ?= 1
WORKERS ?= 8
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
SOURCE = $(DEST) --vision "$(abspath $(VISION))"
MODEL = $(SOURCE) --discs "$(abspath $(DISCS))"
ARMS = All Pure Matched

.PHONY: test inputs train $(ARMS) eval scores check media run
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_transition_*.py tests/test_packed_*.py tests/test_handoff_*.py tests/test_writer_*.py tests/test_shared_vision.py
inputs:
	cd ../dev && $(CPU) transition_inputs.py $(SOURCE) --parent "$(abspath $(PARENT))" --full "$(abspath $(FULL))" --workers $(WORKERS)
train: $(ARMS)
$(ARMS):
	cd ../dev && $(GPU) transition_train.py $(MODEL) --rates "$(abspath $(RATES))" --arm $@
eval:
	cd ../dev && set -e && for arm in $(ARMS); do $(GPU) transition_eval.py $(MODEL) --full "$(abspath $(FULL))" --arm "$$arm" --only eval; done
scores:
	cd ../dev && set -e && for arm in $(ARMS); do $(CPU) transition_eval.py $(MODEL) --full "$(abspath $(FULL))" --arm "$$arm" --only score --workers $(WORKERS); done
check:
	cd ../dev && $(GPU) transition_check.py $(MODEL) --full "$(abspath $(FULL))" --parent "$(abspath $(PARENT))" --rates "$(abspath $(RATES))"
media:
	cd ../dev && $(CPU) transition_media.py $(DEST) --full "$(abspath $(FULL))"
run:
	$(MAKE) inputs
	$(MAKE) -j2 train
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) check
	$(MAKE) media
