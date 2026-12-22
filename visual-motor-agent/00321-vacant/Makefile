# Task 00336. Use the archived vm-00319 recording and a fresh OUT.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00321
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
PARENT ?= $(DATA)/exp_00290
CAL ?= $(DATA)/exp_00300
START ?= $(DATA)/exp_00317
CARD ?= 1
WORKERS ?= 32
SCORE_WORKERS ?= 8
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
MODEL = $(DEST) --vision "$(abspath $(VISION))" --discs "$(abspath $(DISCS))"
PRIOR ?= $(DATA)/exp_00309
COURT ?= $(DATA)/exp_00319
STREAM = --court "$(abspath $(COURT))"
VETO ?= $(DATA)/exp_00320
SOURCE = $(STREAM) --parent "$(abspath $(PARENT))" --cal "$(abspath $(CAL))" --start "$(abspath $(START))"
DEV ?= ../dev

.PHONY: test route train eval check media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_vacant*.py tests/test_veto*.py tests/test_fourth*.py tests/test_competition*.py tests/test_absence*.py tests/test_steady*.py tests/test_packed*.py tests/test_writer*.py
route:
	cd "$(DEV)" && $(CPU) vacant_route.py $(DEST) --veto "$(abspath $(VETO))" $(SOURCE)
train:
	cd "$(DEV)" && $(GPU) vacant_train.py $(MODEL) --start "$(abspath $(START))" $(STREAM)
eval:
	cd "$(DEV)" && $(GPU) veto_eval.py $(MODEL) --workers $(SCORE_WORKERS)
check:
	cd "$(DEV)" && $(GPU) vacant_check.py $(MODEL) --prior "$(abspath $(PRIOR))" $(SOURCE) --replay --workers $(SCORE_WORKERS)
media:
	cd "$(DEV)" && $(CPU) vacant_media.py $(DEST) --veto "$(abspath $(VETO))" $(STREAM)
run:
	$(MAKE) route
	$(MAKE) train
	$(MAKE) eval
	$(MAKE) check
	$(MAKE) media
