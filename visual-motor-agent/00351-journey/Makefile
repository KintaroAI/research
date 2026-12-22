# Task 00366. Fresh output directory per horizon.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00351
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
END ?= 52596
ARMS = Journey
SOURCE = $(MODEL) --letter "$(abspath $(LETTER))"
STATE = $(MODEL) --three "$(abspath $(THREE))" --four "$(abspath $(FOUR))"
TICKS = 0 500 3000 4096 4596 6000 $(if $(filter 52596,$(END)),12000 24000 28000 32000 36000 40000 44000 48000 52000 52596)
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_journey*.py tests/test_shuffles*.py tests/test_cohere*.py tests/test_guard*.py tests/test_uneven*.py tests/test_temper*.py tests/test_resident*.py tests/test_repack*.py tests/test_nearby*.py tests/test_circuit*.py tests/test_relative*.py tests/test_cede*.py tests/test_radiusread*.py tests/test_interleave*.py tests/test_fresh*.py tests/test_twokeys*.py tests/test_buffer*.py tests/test_return_*.py tests/test_retire*.py tests/test_tolerance*.py tests/test_bound*.py tests/test_vacant*.py tests/test_synapse*.py tests/test_veto*.py tests/test_competition*.py tests/test_absence*.py tests/test_steady*.py tests/test_packed*.py tests/test_writer*.py
SHUFFLES ?= $(DATA)/exp_00350
UNEVEN ?= $(DATA)/exp_00349
NEARBY ?= $(DATA)/exp_00339
RELATIVE ?= $(DATA)/exp_00337
TAPE = --shuffles "$(abspath $(SHUFFLES))" --uneven "$(abspath $(UNEVEN))"
STARTER = --relative "$(abspath $(RELATIVE))"
OPENING = --nearby "$(abspath $(NEARBY))" $(STARTER)
BANK = --parent "$(abspath $(PARENT))" --cal "$(abspath $(CAL))"
.PHONY: test inputs route train eval check media run
inputs:
	cd "$(DEV)" && $(CPU) journey_inputs.py $(MODEL) $(TAPE) --workers $(WORKERS)
route:
	cd "$(DEV)" && $(CPU) journey_route.py $(DEST) $(OPENING) $(BANK) --end $(END)
train:
	cd "$(DEV)" && $(GPU) journey_train.py $(MODEL) $(STARTER) --end $(END)
eval:
	cd "$(DEV)" && $(GPU) journey_eval.py $(SOURCE) --ticks $(TICKS) --workers $(SCORE_WORKERS)
check:
	cd "$(DEV)" && $(GPU) journey_check.py $(SOURCE) $(TAPE) $(OPENING) $(BANK) --replay --workers $(SCORE_WORKERS)
media:
	cd "$(DEV)" && $(CPU) journey_media.py $(DEST) $(TAPE) $(STARTER) --discs "$(abspath $(DISCS))" --ticks $(TICKS)
run:
	$(MAKE) inputs
	$(MAKE) route
	$(MAKE) train
	$(MAKE) eval
	$(MAKE) check
	$(MAKE) media
