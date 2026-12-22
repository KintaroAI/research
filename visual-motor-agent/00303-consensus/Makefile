# Task 00318. Run in an empty OUT using the archived inputs.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00303
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
TAPE ?= $(DATA)/exp_00243/tapes/discs_s1/frames.npy
PARENT ?= $(DATA)/exp_00290
CAL ?= $(DATA)/exp_00300
WINDOW ?= $(DATA)/exp_00301
RATES ?= $(DATA)/exp_00294
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
INPUTS = $(DEST) --vision "$(abspath $(VISION))" --discs "$(abspath $(DISCS))" --tape "$(abspath $(TAPE))"
PROBE = $(INPUTS) --parent "$(abspath $(PARENT))" --cal "$(abspath $(CAL))" --window "$(abspath $(WINDOW))"
ARMS = Single Seven

.PHONY: test inputs preflight train $(ARMS) eval scores check media run
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_consensus*.py tests/test_window*.py tests/test_familiarity*.py tests/test_packed_*.py tests/test_writer_*.py tests/test_vectors_*.py tests/test_rates*.py tests/test_assignment_*.py tests/test_spread_check.py tests/test_suffix_*.py tests/test_joint_*.py tests/test_cross_*.py tests/test_shared_vision.py
inputs:
	cd ../dev && $(CPU) consensus_inputs.py $(PROBE) --workers 4
preflight:
	cd ../dev && $(CPU) consensus_check.py $(PROBE) --inputs-only
train: $(ARMS)
$(ARMS):
	cd ../dev && $(GPU) consensus_train.py $(INPUTS) --rates "$(abspath $(RATES))" --arm $@
eval:
	cd ../dev && set -e && for arm in $(ARMS); do $(GPU) consensus_eval.py $(DEST) --vision "$(abspath $(VISION))" --discs "$(abspath $(DISCS))" --arm "$$arm" --only eval; done
scores:
	cd ../dev && set -e && for arm in $(ARMS); do $(CPU) consensus_eval.py $(DEST) --arm "$$arm" --only score --workers 8; done
check:
	cd ../dev && $(GPU) consensus_check.py $(PROBE) --rates "$(abspath $(RATES))"
media:
	cd ../dev && $(CPU) consensus_media.py $(DEST) --cal "$(abspath $(CAL))"
run:
	$(MAKE) inputs
	$(MAKE) preflight
	$(MAKE) -j2 train
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) check
	$(MAKE) media
