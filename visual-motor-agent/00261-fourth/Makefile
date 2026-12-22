# Task 00276. Use an empty OUT. The 48k extension is conditional on the recorded scores.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00261
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
BASELINE ?= $(DATA)/exp_00253
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
ARGS = $(DEST) --vision "$(abspath $(VISION))" --discs "$(abspath $(DISCS))" --stride 4 --lr 0.0000075
REF = --baseline "$(abspath $(BASELINE))"

.NOTPARALLEL:
.PHONY: test parity run tables check media
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_joint_train.py tests/test_joint_scores.py tests/test_joint_check.py tests/test_joint_media.py tests/test_revisit_train.py tests/test_revisit_verify.py tests/test_cross_*.py tests/test_shift_scores.py tests/test_folio_eval.py
parity:
	cd ../dev && $(GPU) joint_train.py $(ARGS) --parity
run:
	cd ../dev && $(GPU) joint_train.py $(ARGS)
tables:
	cd ../dev && $(CPU) joint_scores.py $(DEST) $(REF)
check:
	cd ../dev && $(CPU) joint_check.py $(ARGS) $(REF)
media:
	cd ../dev && $(CPU) joint_media.py $(DEST)
