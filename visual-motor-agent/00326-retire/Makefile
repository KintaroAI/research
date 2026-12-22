# Task 00341. Fresh output directory per horizon.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00326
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
DEV ?= ../dev
END ?= 48000
ARMS = Lower Higher
SOURCE = $(MODEL) --letter "$(abspath $(LETTER))"
STATE = $(SOURCE) --start "$(abspath $(START))"
TICKS = 0 500 3000 6000 $(if $(filter 48000,$(END)),12000 24000 28000 32000 36000 40000 44000 48000)
.PHONY: test calibrate route train eval check media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_retire*.py tests/test_tolerance*.py tests/test_bound*.py tests/test_vacant*.py tests/test_synapse*.py tests/test_veto*.py tests/test_competition*.py tests/test_absence*.py tests/test_steady*.py tests/test_packed*.py tests/test_writer*.py
ROUTING = --parent "$(abspath $(PARENT))" --cal "$(abspath $(CAL))"
calibrate:
	cd "$(DEV)" && $(GPU) retire_calibration.py $(MODEL) --start "$(abspath $(START))"
route:
	cd "$(DEV)" && $(CPU) retire_route.py $(DEST) --vision "$(abspath $(VISION))" --letter "$(abspath $(LETTER))" --start "$(abspath $(START))" $(ROUTING) --arms $(ARMS) --end $(END)
train:
	cd "$(DEV)" && for a in $(ARMS); do $(GPU) retire_train.py $(STATE) --arm $$a --end $(END) || exit 1; done
eval:
	cd "$(DEV)" && $(GPU) synapse_eval.py $(SOURCE) --workers $(SCORE_WORKERS) --arms $(ARMS) --ticks $(TICKS)
check:
	cd "$(DEV)" && $(GPU) retire_check.py $(STATE) $(ROUTING) --arms $(ARMS) --replay --workers $(SCORE_WORKERS)
media:
	cd "$(DEV)" && $(CPU) retire_media.py $(DEST) --letter "$(abspath $(LETTER))" --arms $(ARMS) --ticks $(TICKS)
run:
	$(MAKE) calibrate
	$(MAKE) route
	$(MAKE) train
	$(MAKE) eval
	$(MAKE) check
	$(MAKE) media
