# Task 00442. One new run. Reuse the archived vm-00425 and vm-00426 controls.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00427
VISION ?= $(DATA)/exp_00222
SQUARES ?= $(DATA)/exp_00411
PRACTICE ?= $(DATA)/exp_00423
TRACE ?= $(DATA)/exp_00425
TEMP_RUN ?= $(DATA)/exp_00426
CARD ?= 1
EVAL_CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
CUDA = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
GPU = $(CUDA) CUDA_VISIBLE_DEVICES=$(CARD) $(TORCH) -Bu
EVAL = $(CUDA) CUDA_VISIBLE_DEVICES=$(EVAL_CARD) $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))" --practice "$(abspath $(PRACTICE))" --trace "$(abspath $(TRACE))"
MODEL = $(BASE) --vision "$(abspath $(VISION))"
.PHONY: test train audit verify eval scores media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_cursorrepeat*.py tests/test_cursortemp*.py tests/test_cursortrace*.py tests/test_cursorboost*.py tests/test_cursorpractice*.py tests/test_cursorblock*.py tests/test_cursorfade*.py tests/test_cursorloop*.py tests/test_selfplay*.py tests/test_square*.py tests/test_salience*.py
train:
	cd "$(DEV)" && $(GPU) cursortemp_train.py $(MODEL) --arm Repeat
audit:
	cd "$(DEV)" && $(GPU) cursortemp_verify.py --repeat --gpu $(MODEL)
verify:
	cd "$(DEV)" && $(CPU) cursortemp_verify.py --repeat $(BASE)
eval:
	cd "$(DEV)" && $(EVAL) cursortemp_eval.py --repeat $(MODEL) $(FOLLOW)
scores:
	cd "$(DEV)" && $(CPU) cursorrepeat_scores.py --temp-run "$(abspath $(TEMP_RUN))" $(BASE) --parent "$(abspath $(SQUARES))"
	cd "$(DEV)" && $(CPU) cursorrepeat_escape.py --out "$(abspath $(OUT))" --trace "$(abspath $(TRACE))" --temp-run "$(abspath $(TEMP_RUN))"
	cd "$(DEV)" && $(CPU) cursorrepeat_choices.py --out "$(abspath $(OUT))" --temp-run "$(abspath $(TEMP_RUN))"
media:
	cd "$(DEV)" && $(CPU) cursorrepeat_media.py --temp-run "$(abspath $(TEMP_RUN))" --out "$(abspath $(OUT))" --trace "$(abspath $(TRACE))"
run:
	$(MAKE) train
	$(MAKE) verify
	$(MAKE) audit
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) media
