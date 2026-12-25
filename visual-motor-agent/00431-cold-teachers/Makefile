# Task 00446. Only the frozen vision and demonstration data come from previous runs.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00431
VISION ?= $(DATA)/exp_00222
PRACTICE ?= $(DATA)/exp_00423
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))" --practice "$(abspath $(PRACTICE))"
MODEL = $(BASE) --vision "$(abspath $(VISION))"
ARMS = Control Mean Ramp Reward
DEMO = $(addprefix demos-,$(ARMS))
PLAY = $(addprefix play-,$(ARMS))
.PHONY: test train $(DEMO) $(PLAY) demos play verify audit eval eval-demos eval-play scores scores-demos media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_cursorcold*.py tests/test_cursormean*.py tests/test_cursorteach*.py tests/test_cursorrepeat*.py tests/test_cursortemp*.py tests/test_cursortrace*.py tests/test_cursordip*.py tests/test_cursorboost*.py tests/test_cursorpractice*.py tests/test_cursorblock*.py tests/test_cursorfade*.py tests/test_cursorloop*.py tests/test_selfplay*.py tests/test_square*.py tests/test_salience*.py
$(DEMO) $(PLAY):
	cd "$(DEV)" && $(GPU) cursorcold_train.py $(MODEL) --phase $(word 1,$(subst -, ,$@)) --arm $(word 2,$(subst -, ,$@))
demos:
	$(MAKE) -j4 $(DEMO)
play:
	$(MAKE) -j4 $(PLAY)
train:
	$(MAKE) demos
	$(MAKE) play
verify audit:
	cd "$(DEV)" && $(if $(filter audit,$@),$(GPU),$(CPU)) cursorcold_verify.py $(MODEL) --phase demos $(if $(filter audit,$@),--gpu)
	cd "$(DEV)" && $(if $(filter audit,$@),$(GPU),$(CPU)) cursorcold_verify.py $(MODEL) --phase play $(if $(filter audit,$@),--gpu)
eval-demos eval-play:
	cd "$(DEV)" && $(GPU) cursorcold_eval.py $(MODEL) --phase $(patsubst eval-%,%,$@) $(FOLLOW)
eval:
	$(MAKE) eval-demos
	$(MAKE) eval-play
scores-demos scores:
	cd "$(DEV)" && $(CPU) cursorcold_scores.py $(BASE) $(if $(filter scores-demos,$@),--demos-only)
media:
	cd "$(DEV)" && $(CPU) cursorcold_media.py $(BASE)
run:
	$(MAKE) train
	$(MAKE) verify
	$(MAKE) audit
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) media
