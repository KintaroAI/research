# Task 00331. Run in an empty OUT with the tested A-first sequence.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00316
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
PARENT ?= $(DATA)/exp_00290
RATES ?= $(DATA)/exp_00294
PRIOR ?= $(DATA)/exp_00306
ROUTES ?= $(DATA)/exp_00308
CARD ?= 0
WORKERS ?= 8
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
MODEL = $(DEST) --vision "$(abspath $(VISION))" --discs "$(abspath $(DISCS))"
SOURCE = $(MODEL) --prior "$(abspath $(PRIOR))" --parent "$(abspath $(PARENT))" --rates "$(abspath $(RATES))" --routes "$(abspath $(ROUTES))"
ARMS = All Steady

.PHONY: test train $(ARMS) eval scores check media run
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_second_stream*.py tests/test_steady*.py tests/test_selective*.py tests/test_ongoing*.py tests/test_entry*.py tests/test_probation*.py tests/test_transition*.py tests/test_packed*.py tests/test_writer*.py tests/test_shared_vision.py
train: $(ARMS)
$(ARMS):
	cd ../dev && $(GPU) second_stream_train.py $(SOURCE) --arm $@
eval:
	cd ../dev && set -e && for arm in $(ARMS); do $(GPU) second_stream_eval.py $(MODEL) --arm "$$arm" --only eval; done
scores:
	cd ../dev && set -e && for arm in $(ARMS); do $(CPU) second_stream_eval.py $(MODEL) --arm "$$arm" --only score --workers $(WORKERS); done
check:
	cd ../dev && $(GPU) second_stream_check.py $(SOURCE)
media:
	cd ../dev && $(CPU) second_stream_media.py $(DEST) --prior "$(abspath $(PRIOR))"
run:
	$(MAKE) -j2 train
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) check
	$(MAKE) media
