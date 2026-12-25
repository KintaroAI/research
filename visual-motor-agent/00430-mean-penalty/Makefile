# Task 00445. Only Mean trains here. Reuse the three reference trajectories from vm-00429.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00430
VISION ?= $(DATA)/exp_00222
TEACHERS ?= $(DATA)/exp_00429
PRACTICE ?= $(DATA)/exp_00423
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))" --practice "$(abspath $(PRACTICE))"
MODEL = $(BASE) --vision "$(abspath $(VISION))"
REF = --teachers "$(abspath $(TEACHERS))"
.PHONY: train test audit verify eval scores media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_cursormean*.py tests/test_cursorteach*.py tests/test_cursorrepeat*.py tests/test_cursortemp*.py tests/test_cursortrace*.py tests/test_cursordip*.py tests/test_cursorboost*.py tests/test_cursorpractice*.py tests/test_cursorblock*.py tests/test_cursorfade*.py tests/test_cursorloop*.py tests/test_selfplay*.py tests/test_square*.py tests/test_salience*.py
train:
	cd "$(DEV)" && $(GPU) cursormean_train.py $(MODEL) $(REF)
verify:
	cd "$(DEV)" && $(CPU) cursormean_verify.py $(BASE) $(REF)
audit:
	cd "$(DEV)" && $(GPU) cursormean_verify.py --gpu $(MODEL) $(REF)
eval:
	cd "$(DEV)" && $(GPU) cursorteach_eval.py $(MODEL) --mean $(FOLLOW)
scores:
	cd "$(DEV)" && $(CPU) cursormean_scores.py $(BASE) $(REF)
	cd "$(DEV)" && $(CPU) cursormean_timing.py --out "$(abspath $(OUT))" $(REF)
media:
	cd "$(DEV)" && $(CPU) cursormean_media.py --out "$(abspath $(OUT))" $(REF)
run:
	$(MAKE) train
	$(MAKE) verify
	$(MAKE) audit
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) media
