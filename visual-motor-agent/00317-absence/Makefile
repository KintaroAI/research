# Task 00332. Use a fresh OUT. Both continuations share a single set of choices.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00317
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
PARENT ?= $(DATA)/exp_00290
CAL ?= $(DATA)/exp_00300
PRIOR ?= $(DATA)/exp_00309
START ?= $(DATA)/exp_00315
CARD ?= 1
WORKERS ?= 32
SCORE_WORKERS ?= 8
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
MODEL = $(DEST) --vision "$(abspath $(VISION))" --discs "$(abspath $(DISCS))"
SOURCE = --prior "$(abspath $(PRIOR))" --parent "$(abspath $(PARENT))" --cal "$(abspath $(CAL))" --start "$(abspath $(START))"
ARMS = Steady All

.PHONY: test inputs route train $(ARMS) eval scores check media run
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_absence*.py tests/test_second_stream*.py tests/test_steady*.py tests/test_selective*.py tests/test_ongoing*.py tests/test_entry*.py tests/test_probation*.py tests/test_transition*.py tests/test_packed*.py tests/test_writer*.py tests/test_shared_vision.py
inputs:
	cd ../dev && $(CPU) absence_inputs.py $(MODEL) --prior "$(abspath $(PRIOR))" --workers $(WORKERS)
route:
	cd ../dev && $(CPU) absence_route.py $(DEST) $(SOURCE)
train: $(ARMS)
$(ARMS):
	cd ../dev && $(GPU) absence_train.py $(MODEL) --start "$(abspath $(START))" --arm $@
eval:
	cd ../dev && set -e && for arm in $(ARMS); do $(GPU) absence_eval.py $(MODEL) --arm "$$arm" --only eval; done
scores:
	cd ../dev && set -e && for arm in $(ARMS); do $(CPU) absence_eval.py $(MODEL) --arm "$$arm" --only score --workers $(SCORE_WORKERS); done
check:
	cd ../dev && $(GPU) absence_check.py $(MODEL) $(SOURCE)
media:
	cd ../dev && $(CPU) absence_media.py $(DEST)
run:
	$(MAKE) inputs
	$(MAKE) route
	$(MAKE) -j2 train
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) check
	$(MAKE) media
