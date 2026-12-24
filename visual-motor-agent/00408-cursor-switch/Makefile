# Task 00423. Choose a fresh output folder.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00408
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
MILLION ?= $(DATA)/exp_00402
CURSOR ?= $(DATA)/exp_00407
CARD ?= 1
EVAL_CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
CUDA = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
GPU = $(CUDA) CUDA_VISIBLE_DEVICES=$(CARD) $(TORCH) -Bu
EVAL = $(CUDA) CUDA_VISIBLE_DEVICES=$(EVAL_CARD) $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
STUDY = $(DEST) --number 408
MODEL = $(STUDY) --vision "$(abspath $(VISION))"
START = $(MODEL) --million "$(abspath $(MILLION))" --discs "$(abspath $(DISCS))" --parent "$(abspath $(CURSOR))"
REF = $(STUDY) --parent "$(abspath $(CURSOR))"
.PHONY: prepare train verify eval check scores controls media test run
prepare:
	mkdir -p "$(OUT)"
	cd "$(DEV)" && $(CPU) command_train.py prepare $(STUDY) --parent "$(abspath $(CURSOR))"
	cd "$(DEV)" && $(CPU) command_reference.py prepare $(REF)
train:
	cd "$(DEV)" && $(GPU) command_train.py train $(START) --arm Mixed
	cd "$(DEV)" && $(GPU) command_train.py train $(START) --arm Fresh
verify:
	cd "$(DEV)" && $(GPU) command_verify.py $(START) --arm Mixed
	cd "$(DEV)" && $(GPU) command_verify.py $(START) --arm Fresh
eval:
	cd "$(DEV)" && $(EVAL) command_eval.py eval $(MODEL)
check:
	cd "$(DEV)" && $(CPU) command_eval.py check $(STUDY)
scores:
	cd "$(DEV)" && $(CPU) command_eval.py scores $(STUDY)
controls:
	cd "$(DEV)" && $(CPU) command_reference.py check $(REF)
media:
	cd "$(DEV)" && $(CPU) command_media.py $(DEST)
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_command*.py tests/test_cursor*.py tests/test_salience*.py tests/test_ratecontrol*.py
run:
	$(MAKE) prepare
	$(MAKE) train
	$(MAKE) verify
	$(MAKE) eval
	$(MAKE) check
	$(MAKE) scores
	$(MAKE) controls
	$(MAKE) media
