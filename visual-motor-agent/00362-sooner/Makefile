# Task 00377. Joint disturbance and motion run.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00362
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
PARENT ?= $(DATA)/exp_00290
CAL ?= $(DATA)/exp_00300
LETTER ?= $(DATA)/exp_00318
VETO ?= $(DATA)/exp_00320
FRESH ?= $(DATA)/exp_00332
CEDE ?= $(DATA)/exp_00336
ISOLATE ?= $(DATA)/exp_00353
SMOOTH ?= $(DATA)/exp_00356
RECOVER ?= $(DATA)/exp_00360
CARD ?= 1
WORKERS ?= 16
SCORE_WORKERS ?= 8
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
MODEL = $(DEST) --vision "$(abspath $(VISION))" --discs "$(abspath $(DISCS))"
START = --fresh "$(abspath $(FRESH))"
RECORD = --cede "$(abspath $(CEDE))" --smooth "$(abspath $(SMOOTH))"
BANK = $(START) --parent "$(abspath $(PARENT))" --cal "$(abspath $(CAL))" --veto "$(abspath $(VETO))" --recover "$(abspath $(RECOVER))"
REFERENCE = --isolate "$(abspath $(ISOLATE))"
.PHONY: test route train eval check media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_sooner*.py tests/test_arrivals*.py tests/test_recover*.py tests/test_twice*.py tests/test_peak*.py tests/test_smooth*.py tests/test_scramble*.py tests/test_isolate*.py tests/test_motiongate*.py tests/test_cohere*.py tests/test_relative*.py tests/test_cede*.py tests/test_veto*.py tests/test_buffer*.py
route:
	cd "$(DEV)" && $(CPU) sooner_route.py $(DEST) $(BANK)
train:
	cd "$(DEV)" && $(GPU) recover_train.py $(MODEL) $(START) --arms Cede --end 10096
eval:
	cd "$(DEV)" && $(GPU) recover_eval.py $(MODEL) --letter "$(abspath $(LETTER))" --workers $(SCORE_WORKERS)
check:
	cd "$(DEV)" && $(GPU) sooner_check.py $(MODEL) $(RECORD) $(BANK) $(REFERENCE) --letter "$(abspath $(LETTER))" --arms Cede --replay --workers $(SCORE_WORKERS)
media:
	cd "$(DEV)" && $(CPU) sooner_media.py $(DEST) --recover "$(abspath $(RECOVER))" --discs "$(abspath $(DISCS))"
	cd "$(DEV)" && $(CPU) sooner_gallery.py $(DEST)
run:
	$(MAKE) route
	$(MAKE) train
	$(MAKE) eval
	$(MAKE) check
	$(MAKE) media
