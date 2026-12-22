# Task 00342. Fresh output directory per horizon.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00327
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
DEV ?= ../dev
END ?= 48000
ARMS = Three Four
SOURCE = $(MODEL) --letter "$(abspath $(LETTER))"
STATE = $(MODEL) --three "$(abspath $(THREE))" --four "$(abspath $(FOUR))"
TICKS = 0 500 1000 2000 3000 6000 $(if $(filter 48000,$(END)),12000 24000 28000 32000 36000 40000 44000 48000)
.PHONY: test inputs route train eval check media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_return_*.py tests/test_retire*.py tests/test_tolerance*.py tests/test_bound*.py tests/test_vacant*.py tests/test_synapse*.py tests/test_veto*.py tests/test_competition*.py tests/test_absence*.py tests/test_steady*.py tests/test_packed*.py tests/test_writer*.py
ROUTING = --parent "$(abspath $(PARENT))" --cal "$(abspath $(CAL))"
inputs:
	cd "$(DEV)" && $(CPU) return_inputs.py $(SOURCE) --workers $(WORKERS)
route:
	cd "$(DEV)" && $(CPU) return_route.py $(DEST) --three "$(abspath $(THREE))" --four "$(abspath $(FOUR))" $(ROUTING) --arms $(ARMS) --end $(END)
train:
	cd "$(DEV)" && for a in $(ARMS); do $(GPU) return_train.py $(STATE) --arm $$a --end $(END) || exit 1; done
eval:
	cd "$(DEV)" && $(GPU) return_eval.py $(SOURCE) --workers $(SCORE_WORKERS) --arms $(ARMS) --ticks $(TICKS)
check:
	cd "$(DEV)" && $(GPU) return_check.py $(STATE) --letter "$(abspath $(LETTER))" $(ROUTING) --arms $(ARMS) --replay --workers $(SCORE_WORKERS)
media:
	cd "$(DEV)" && $(CPU) return_media.py $(DEST) --arms $(ARMS) --ticks $(TICKS)
run:
	$(MAKE) inputs
	$(MAKE) route
	$(MAKE) train
	$(MAKE) eval
	$(MAKE) check
	$(MAKE) media
