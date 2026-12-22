# Task 00319. Run in an empty OUT.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00304
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
PARENT ?= $(DATA)/exp_00290
FULL ?= $(DATA)/exp_00291
RATES ?= $(DATA)/exp_00294
PRIOR ?= $(DATA)/exp_00297
RADIUS ?= $(DATA)/exp_00298
CARD ?= 1
WORKERS ?= 8
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
SOURCE = $(DEST) --vision "$(abspath $(VISION))"
MODEL = $(SOURCE) --discs "$(abspath $(DISCS))"
ARMS = Patch Radius
PROGRAM = reassign_run.py $(DEST) --full "$(abspath $(FULL))"
WEIGHTS = --vision "$(abspath $(VISION))" --discs "$(abspath $(DISCS))"
DATASETS = --prior "$(abspath $(PRIOR))" --radius "$(abspath $(RADIUS))"

.PHONY: test inputs train $(ARMS) eval scores check media run
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_reassign*.py tests/test_radius*.py tests/test_transition_*.py tests/test_packed_*.py tests/test_handoff_*.py tests/test_writer_*.py tests/test_shared_vision.py
inputs:
	cd ../dev && $(CPU) $(PROGRAM) inputs $(DATASETS)
train: $(ARMS)
$(ARMS):
	cd ../dev && $(GPU) $(PROGRAM) train $(WEIGHTS) --rates "$(abspath $(RATES))" --arm $@
eval:
	cd ../dev && set -e && for arm in $(ARMS); do $(GPU) $(PROGRAM) eval $(WEIGHTS) --arm "$$arm"; done
scores:
	cd ../dev && set -e && for arm in $(ARMS); do $(CPU) $(PROGRAM) score $(WEIGHTS) --arm "$$arm" --workers $(WORKERS); done
check:
	cd ../dev && $(GPU) reassign_check.py $(MODEL) $(DATASETS) --full "$(abspath $(FULL))" --parent "$(abspath $(PARENT))" --rates "$(abspath $(RATES))"
media:
	cd ../dev && $(CPU) reassign_media.py $(DEST) --prior "$(abspath $(PRIOR))" --full "$(abspath $(FULL))"
run:
	$(MAKE) inputs
	$(MAKE) -j2 train
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) check
	$(MAKE) media
