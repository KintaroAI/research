# Task 00468. More examples of unsuccessful attempts at an internal wall.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00453
VISION ?= $(DATA)/exp_00451
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
PARENT ?= $(DATA)/exp_00452
BASE = --out "$(abspath $(OUT))"
MODEL = $(BASE) --vision "$(abspath $(VISION))"
SOURCE = $(MODEL) --parent "$(abspath $(PARENT))"
CHECK = $(if $(TICK),--tick $(TICK))
.PHONY: test train eval audit verify contacts replay media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_wallpair*.py tests/test_paired*.py tests/test_pairadapt*.py tests/test_mazecursor*.py tests/test_salience*.py tests/test_eight*.py
train:
	cd "$(DEV)" && $(GPU) wallpair_train.py $(SOURCE)
eval:
	cd "$(DEV)" && $(GPU) wallpair_eval.py eval $(MODEL) $(CHECK)
audit:
	cd "$(DEV)" && $(CPU) wallpair_audit.py $(SOURCE)
verify:
	cd "$(DEV)" && $(CPU) wallpair_eval.py verify $(MODEL) $(CHECK)
contacts:
	cd "$(DEV)" && $(CPU) wallpair_eval.py contacts $(SOURCE)
	cd "$(DEV)" && $(CPU) wallpair_distinguish.py $(BASE)
replay:
	cd "$(DEV)" && $(GPU) wallpair_replay.py $(SOURCE)
media:
	cd "$(DEV)" && $(CPU) wallpair_media.py $(BASE)
run:
	$(MAKE) train
	$(MAKE) eval
	$(MAKE) audit
	$(MAKE) verify
	$(MAKE) contacts
	$(MAKE) media
