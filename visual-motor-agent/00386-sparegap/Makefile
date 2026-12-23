# Task 00401. Same hardware for both policies, fresh output directory.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00386
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
TAPE ?= $(DATA)/exp_00243/tapes/discs_s1/frames.npy
CONTROL ?= $(DATA)/exp_00374
CARD ?= 0
SCORE_WORKERS ?= 8
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))" --vision "$(abspath $(VISION))"
DATASET = $(DEST) --discs "$(abspath $(DISCS))" --tape "$(abspath $(TAPE))"
ARMS = Fresh Half
.PHONY: test train $(ARMS) eval check media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_sparegap.py tests/test_alarmgap.py tests/test_threeskills.py tests/test_fivegap.py tests/test_five_*.py tests/test_assignment*.py tests/test_suffix*.py tests/test_joint*.py tests/test_cross*.py tests/test_shared_vision.py tests/test_writer*.py
train: $(ARMS)
$(ARMS):
	cd "$(DEV)" && $(GPU) sparegap.py train $(DATASET) --arm $@
eval:
	cd "$(DEV)" && $(GPU) sparegap.py eval $(DATASET) --workers $(SCORE_WORKERS)
check:
	cd "$(DEV)" && $(GPU) sparegap.py check $(DATASET) --workers $(SCORE_WORKERS) --replay
	cd "$(DEV)" && $(CPU) sparegap.py compare "$(abspath $(OUT))" "$(abspath $(CONTROL))"
media:
	cd "$(DEV)" && $(CPU) sparegap.py media $(DATASET)
run:
	$(MAKE) train
	$(MAKE) eval
	$(MAKE) check
	$(MAKE) media
