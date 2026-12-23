# Task 00399. Same hardware for both policies, fresh output directory.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00384
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
PRIOR ?= $(DATA)/exp_00309
CONTROL ?= $(DATA)/exp_00378
BUDGET ?= $(DATA)/exp_00377
CARD ?= 1
SCORE_WORKERS ?= 8
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))" --vision "$(abspath $(VISION))"
DATASET = $(DEST) --discs "$(abspath $(DISCS))" --prior "$(abspath $(PRIOR))"
ARMS = Shuffle Hold
.PHONY: test train $(ARMS) eval check media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_blindonce.py tests/test_blindfive.py tests/test_liveonce.py tests/test_livefive*.py tests/test_five_*.py tests/test_assignment*.py tests/test_suffix*.py tests/test_joint*.py tests/test_cross*.py tests/test_shared_vision.py tests/test_writer*.py
train: $(ARMS)
$(ARMS):
	cd "$(DEV)" && $(GPU) blindonce.py train $(DATASET) --arm $@
eval:
	cd "$(DEV)" && $(GPU) blindonce.py eval $(DATASET) --workers $(SCORE_WORKERS)
check:
	cd "$(DEV)" && $(GPU) blindonce.py check $(DATASET) --workers $(SCORE_WORKERS) --replay
	cd "$(DEV)" && $(CPU) blindonce.py compare "$(abspath $(OUT))" "$(abspath $(CONTROL))" "$(abspath $(BUDGET))"
media:
	cd "$(DEV)" && $(CPU) blindonce.py media $(DATASET)
run:
	$(MAKE) train
	$(MAKE) eval
	$(MAKE) check
	$(MAKE) media
