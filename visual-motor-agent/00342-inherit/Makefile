# Task 00357. Fresh output directory per horizon.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00342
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
LETTER ?= $(DATA)/exp_00318
PRIOR ?= $(DATA)/exp_00309
FOUR ?= $(DATA)/exp_00325
THREE ?= $(DATA)/exp_00326
PREVIOUS ?= $(DATA)/exp_00327
BUFFER ?= $(DATA)/exp_00328
SPLIT ?= $(DATA)/exp_00329
DEV ?= ../dev
REPACK ?= $(DATA)/exp_00340
ARMS = Full Values Base
SOURCE = $(MODEL) --letter "$(abspath $(LETTER))"
STATE = $(MODEL) --three "$(abspath $(THREE))" --four "$(abspath $(FOUR))"
TICKS = 0 44 64 100 150 250 500 1000 3000 6000
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_inherit*.py tests/test_repack*.py tests/test_nearby*.py tests/test_circuit*.py tests/test_relative*.py tests/test_cede*.py tests/test_radiusread*.py tests/test_interleave*.py tests/test_fresh*.py tests/test_twokeys*.py tests/test_buffer*.py tests/test_return_*.py tests/test_retire*.py tests/test_tolerance*.py tests/test_bound*.py tests/test_vacant*.py tests/test_synapse*.py tests/test_veto*.py tests/test_competition*.py tests/test_absence*.py tests/test_steady*.py tests/test_packed*.py tests/test_writer*.py
RELATIVE ?= $(DATA)/exp_00337
NEARBY ?= $(DATA)/exp_00339
OPENING = --nearby "$(abspath $(NEARBY))" --relative "$(abspath $(RELATIVE))"
BANK = --parent "$(abspath $(PARENT))" --cal "$(abspath $(CAL))"
.PHONY: test route train eval check media run
route:
	cd "$(DEV)" && $(CPU) inherit_route.py $(DEST) $(OPENING) $(BANK) --arms $(ARMS)
train:
	cd "$(DEV)" && $(GPU) inherit_train.py $(MODEL) --relative "$(abspath $(RELATIVE))" --arms $(ARMS)
eval:
	cd "$(DEV)" && $(GPU) inherit_eval.py $(SOURCE) --arms $(ARMS) --ticks $(TICKS) --workers $(SCORE_WORKERS)
check:
	cd "$(DEV)" && $(GPU) inherit_check.py $(SOURCE) $(OPENING) $(BANK) --arms $(ARMS) --repack "$(abspath $(REPACK))" --replay --workers $(SCORE_WORKERS)
media:
	cd "$(DEV)" && $(CPU) inherit_media.py $(DEST) $(OPENING) --discs "$(abspath $(DISCS))" --arms $(ARMS) --ticks $(TICKS)
run:
	$(MAKE) route
	$(MAKE) train
	$(MAKE) eval
	$(MAKE) check
	$(MAKE) media
