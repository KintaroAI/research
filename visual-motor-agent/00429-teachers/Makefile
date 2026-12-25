# Task 00444. vm-00423 supplies the earlier comparison and the optimizer for all four 3090 runs.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00429
VISION ?= $(DATA)/exp_00222
SQUARES ?= $(DATA)/exp_00411
PRACTICE ?= $(DATA)/exp_00423
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))" --practice "$(abspath $(PRACTICE))"
MODEL = $(BASE) --vision "$(abspath $(VISION))"
.PHONY: Control control-eval test train Frozen Slow Reward audit verify eval scores media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_cursorteach*.py tests/test_cursorrepeat*.py tests/test_cursortemp*.py tests/test_cursortrace*.py tests/test_cursordip*.py tests/test_cursorboost*.py tests/test_cursorpractice*.py tests/test_cursorblock*.py tests/test_cursorfade*.py tests/test_cursorloop*.py tests/test_selfplay*.py tests/test_square*.py tests/test_salience*.py
train:
	$(MAKE) -j4 Frozen Slow Reward Control
Control:
	cd "$(DEV)" && $(GPU) cursorteach_control.py $(MODEL)
Frozen Slow Reward:
	cd "$(DEV)" && $(GPU) cursorteach_train.py $(MODEL) --arm $@
audit:
	cd "$(DEV)" && $(GPU) cursorteach_verify.py --gpu $(MODEL)
	cd "$(DEV)" && $(GPU) cursorteach_control_verify.py --gpu $(MODEL)
verify:
	cd "$(DEV)" && $(CPU) cursorteach_verify.py $(BASE)
	cd "$(DEV)" && $(CPU) cursorteach_control_verify.py $(BASE)
eval:
	cd "$(DEV)" && $(GPU) cursorteach_eval.py $(MODEL) $(FOLLOW)
control-eval:
	cd "$(DEV)" && $(GPU) cursorteach_eval.py $(MODEL) --control
scores:
	cd "$(DEV)" && $(CPU) cursorteach_scores.py $(BASE) --parent "$(abspath $(SQUARES))"
	cd "$(DEV)" && $(CPU) cursorteach_retention.py $(BASE)
media:
	cd "$(DEV)" && $(CPU) cursorteach_media.py $(BASE)
run:
	$(MAKE) train
	$(MAKE) verify
	$(MAKE) audit
	$(MAKE) eval
	$(MAKE) control-eval
	$(MAKE) scores
	$(MAKE) media
