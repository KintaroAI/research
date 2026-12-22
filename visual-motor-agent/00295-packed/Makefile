# Task 00310. Run in an empty OUT using the archived inputs.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00295
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
TAPE ?= $(DATA)/exp_00243/tapes/discs_s1/frames.npy
PARENT ?= $(DATA)/exp_00290
FULL ?= $(DATA)/exp_00291
RATES ?= $(DATA)/exp_00294
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
INPUTS = $(DEST) --vision "$(abspath $(VISION))" --discs "$(abspath $(DISCS))" --tape "$(abspath $(TAPE))" --parent "$(abspath $(PARENT))" --rates "$(abspath $(RATES))"
ARMS = Spread Guard

.PHONY: test train $(ARMS) eval scores check media run
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_packed_*.py tests/test_writer_*.py tests/test_vectors_*.py tests/test_rates*.py tests/test_assignment_*.py tests/test_spread_check.py tests/test_suffix_*.py tests/test_joint_*.py tests/test_cross_*.py tests/test_shared_vision.py
train: $(ARMS)
$(ARMS):
	cd ../dev && $(GPU) packed_train.py $(INPUTS) --arm $@
eval:
	cd ../dev && set -e && for arm in $(ARMS); do $(GPU) packed_eval.py $(DEST) --vision "$(abspath $(VISION))" --discs "$(abspath $(DISCS))" --arm "$$arm" --only eval; done
scores:
	cd ../dev && set -e && for arm in $(ARMS); do $(CPU) packed_eval.py $(DEST) --arm "$$arm" --only score --workers 8; done
check:
	cd ../dev && $(GPU) packed_check.py $(INPUTS) --full "$(abspath $(FULL))"
media:
	cd ../dev && $(CPU) packed_media.py $(DEST) --full "$(abspath $(FULL))" --rates "$(abspath $(RATES))"
run:
	$(MAKE) -j2 train
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) check
	$(MAKE) media
