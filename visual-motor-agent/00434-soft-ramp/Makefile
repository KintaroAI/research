# Task 00449. Mild sampling on the frozen grid followed by two matched continuations.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00434
PARENT ?= $(DATA)/exp_00432
FORK ?= $(DATA)/exp_00433
VISION ?= $(DATA)/exp_00222
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))" --parent "$(abspath $(PARENT))" --fork "$(abspath $(FORK))"
MODEL = $(BASE) --vision "$(abspath $(VISION))"
.PHONY: test pilot verify-pilot pilot-scores train Greedy Mild eval verify audit scores media margins run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_cursorsoft*.py tests/test_cursorfork*.py tests/test_cursorstretch*.py tests/test_cursorcold*.py tests/test_cursorteach*.py tests/test_cursorblock*.py tests/test_cursortemp*.py tests/test_cursorfade*.py tests/test_square*.py
pilot:
	cd "$(DEV)" && $(GPU) cursorsoft_pilot.py $(MODEL)
verify-pilot:
	cd "$(DEV)" && $(CPU) cursorsoft_verify.py $(MODEL) --pilot
pilot-scores:
	cd "$(DEV)" && $(CPU) cursorsoft_scores.py $(BASE) --pilot-only
Greedy Mild:
	cd "$(DEV)" && $(GPU) cursorsoft_train.py $(MODEL) --arm "$@"
train:
	$(MAKE) -j2 Greedy Mild
eval:
	cd "$(DEV)" && $(GPU) cursorsoft_eval.py $(MODEL) $(FOLLOW)
verify audit:
	cd "$(DEV)" && $(if $(filter audit,$@),$(GPU),$(CPU)) cursorsoft_verify.py $(MODEL) $(if $(filter audit,$@),--gpu)
margins:
	cd "$(DEV)" && $(CPU) cursorsoft_margins.py --out "$(abspath $(OUT))"
scores media:
	cd "$(DEV)" && $(CPU) cursorsoft_$@.py $(BASE)
run:
	$(MAKE) pilot
	$(MAKE) verify-pilot
	$(MAKE) pilot-scores
	$(MAKE) train
	$(MAKE) eval
	$(MAKE) verify
	$(MAKE) audit
	$(MAKE) margins
	$(MAKE) scores
	$(MAKE) media
