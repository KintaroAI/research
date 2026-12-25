# Task 00459. Fresh four-frame vision training, static and moving evaluations.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00444
VISION ?= $(DATA)/exp_00222
STATIC ?= $(DATA)/exp_00443
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))"
SOURCE = --static "$(abspath $(STATIC))" --vision "$(abspath $(VISION))"
OLD = $(abspath $(STATIC))/$$( $(PYTHON) -c 'import json; print(json.load(open("$(abspath $(OUT))/selection.json"))["weights"])' )
NEW = $(abspath $(OUT))/Moving/vision_40000.pt

.NOTPARALLEL:
.PHONY: test run prepare choose train static moving scores verify media replay
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_movingboard*.py tests/test_passdepth*.py tests/test_twopass*.py tests/test_flatstrip*.py tests/test_cmdtexture*.py tests/test_manyblocks*.py tests/test_boardvision*.py tests/test_visionloop*.py
prepare:
	cd "$(DEV)" && $(CPU) movingboard_train.py prepare $(BASE)
choose:
	cd "$(DEV)" && $(CPU) movingboard_train.py choose $(BASE) $(SOURCE)
train:
	cd "$(DEV)" && $(GPU) movingboard_train.py train $(BASE) $(SOURCE)
static:
	cd "$(DEV)" && $(GPU) movingboard_eval.py $(BASE) --arm Static --weights "$(OLD)"
moving:
	cd "$(DEV)" && $(GPU) movingboard_eval.py $(BASE) --arm Moving --weights "$(NEW)"
scores:
	cd "$(DEV)" && $(CPU) movingboard_scores.py $(BASE) --arm Static
	cd "$(DEV)" && $(CPU) movingboard_scores.py $(BASE) --arm Moving
verify:
	cd "$(DEV)" && $(CPU) movingboard_verify.py $(BASE) $(SOURCE)
media:
	cd "$(DEV)" && $(CPU) movingboard_media.py $(BASE)
replay:
	cd "$(DEV)" && $(GPU) movingboard_replay.py $(BASE) $(SOURCE)
run: prepare choose static train moving scores verify media
