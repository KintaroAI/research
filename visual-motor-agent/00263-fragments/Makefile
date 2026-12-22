# Task 00278. Use an empty OUT. The 48k extension is conditional on the recorded scores.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00263
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
BASELINE ?= $(DATA)/exp_00261
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
ARGS = $(DEST) --vision "$(abspath $(VISION))" --discs "$(abspath $(DISCS))" --method fragments --stride 4 --lr 0.0000075
REF = --baseline "$(abspath $(BASELINE))"

LEARN = $(GPU) dream_train.py $(ARGS)
EXAM = $(GPU) dream_exam.py $(DEST) --vision "$(abspath $(VISION))" $(REF)
.NOTPARALLEL:
.PHONY: test parity run check media
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_dream_train.py tests/test_dream_check.py tests/test_dream_media.py tests/test_dream_exam.py tests/test_joint_scores.py tests/test_joint_check.py tests/test_joint_media.py tests/test_cross_*.py tests/test_shift_scores.py
parity:
	cd ../dev && $(LEARN) --parity
run:
	cd ../dev && $(LEARN)
	cd ../dev && $(EXAM)
	cd ../dev && if test -f "$(abspath $(OUT))/confirm.flag"; then $(LEARN) --extend && $(EXAM) --extend; fi
check:
	cd ../dev && $(CPU) dream_check.py $(ARGS) $(REF)
media:
	cd ../dev && $(CPU) joint_media.py $(DEST)
