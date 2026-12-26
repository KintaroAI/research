# Task 00469. Open-loop prediction on legal walks, blocked moves and free play.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00454
VISION ?= $(DATA)/exp_00451
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
PARENT ?= $(DATA)/exp_00453
BASE = --out "$(abspath $(OUT))"
MODEL = $(BASE) --vision "$(abspath $(VISION))"
SOURCE = $(MODEL) --parent "$(abspath $(PARENT))"
CHECK = $(if $(TICK),--tick $(TICK))
.PHONY: test eval verify media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_longdream*.py tests/test_wallpair*.py tests/test_paired*.py tests/test_pairadapt*.py tests/test_mazecursor*.py tests/test_salience*.py tests/test_eight*.py
eval:
	cd "$(DEV)" && $(GPU) longdream.py $(SOURCE) $(CHECK)
verify:
	cd "$(DEV)" && $(CPU) longdream_verify.py $(SOURCE) $(CHECK)
	$(if $(TICK),,cd "$(DEV)" && $(CPU) longdream_contacts.py $(BASE))
media:
	cd "$(DEV)" && $(CPU) longdream_media.py $(BASE)
run:
	$(MAKE) eval
	$(MAKE) verify
	$(MAKE) media
