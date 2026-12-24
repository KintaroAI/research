# Task 00425. Choose a fresh output folder.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00410
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
MILLION ?= $(DATA)/exp_00402
CURSOR ?= $(DATA)/exp_00407
SWITCH ?= $(DATA)/exp_00408
RECOVERY ?= $(DATA)/exp_00409
CARD ?= 1
EVAL_CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
CUDA = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
GPU = $(CUDA) CUDA_VISIBLE_DEVICES=$(CARD) $(TORCH) -Bu
EVAL = $(CUDA) CUDA_VISIBLE_DEVICES=$(EVAL_CARD) $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
STUDY = $(DEST) --number 410
MODEL = $(STUDY) --vision "$(abspath $(VISION))"
START = $(MODEL) --million "$(abspath $(MILLION))" --discs "$(abspath $(DISCS))" --parent "$(abspath $(CURSOR))"
REF = $(STUDY) --parent "$(abspath $(CURSOR))" --switch "$(abspath $(SWITCH))" --recovery "$(abspath $(RECOVERY))" --switch-sha 572b2fa085ebe0455cd4e0a0e2d16f0347a9ddbe9407ceda6d1d6766c161cf8f --recovery-sha 6bf32b49595f42c33448289c7e07ca2328044fe972238c90c4c302ab1091178f
.PHONY: prepare train verify eval check scores controls media test run motion
prepare:
	mkdir -p "$(OUT)"
	cd "$(DEV)" && $(CPU) command_train.py prepare $(STUDY) --parent "$(abspath $(CURSOR))"
	cd "$(DEV)" && $(CPU) command_reference.py prepare $(REF)
train:
	cd "$(DEV)" && $(EVAL) command_train.py train $(START) --arm Slow
	cd "$(DEV)" && $(GPU) command_train.py train $(START) --arm Random
	cd "$(DEV)" && $(GPU) command_train.py train $(START) --arm Thirty
verify:
	cd "$(DEV)" && $(EVAL) command_verify.py $(START) --arm Slow
	cd "$(DEV)" && $(GPU) command_verify.py $(START) --arm Random
	cd "$(DEV)" && $(GPU) command_verify.py $(START) --arm Thirty
eval:
	cd "$(DEV)" && $(EVAL) command_eval.py eval $(MODEL)
check:
	cd "$(DEV)" && $(CPU) command_eval.py check $(STUDY)
scores:
	cd "$(DEV)" && $(CPU) command_eval.py scores $(STUDY)
controls:
	cd "$(DEV)" && $(CPU) command_reference.py check $(REF)
motion:
	cd "$(DEV)" && $(EVAL) command_motion.py $(DEST) --vision "$(abspath $(VISION))"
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
	$(MAKE) motion
	$(MAKE) media
