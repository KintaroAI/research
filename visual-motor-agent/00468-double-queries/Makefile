# Task 00483. Double the frequency of one-step board queries during greedy play.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00468
QUERY_RUN ?= $(DATA)/exp_00467
RANDOM_RUN ?= $(DATA)/exp_00466
REFERENCE ?= $(DATA)/exp_00465
PREVIOUS ?= $(DATA)/exp_00464
CONTROL ?= $(DATA)/exp_00463
FIRST ?= $(DATA)/exp_00452
PARENT ?= $(DATA)/exp_00453
VISION ?= $(DATA)/exp_00451
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
COMPARE = --query-run "$(abspath $(QUERY_RUN))" --random-run "$(abspath $(RANDOM_RUN))" $(BASE) --reference "$(abspath $(REFERENCE))"
BASE = --previous "$(abspath $(PREVIOUS))" --out "$(abspath $(OUT))"
MODEL = $(BASE) --vision "$(abspath $(VISION))"
SOURCE = $(COMPARE) --vision "$(abspath $(VISION))" --control "$(abspath $(CONTROL))" --parent "$(abspath $(PARENT))" --first "$(abspath $(FIRST))"
.PHONY: test play eval scores verify media replay run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_boardqueries*.py tests/test_randommoves*.py tests/test_longmentor*.py tests/test_mazementor*.py tests/test_livemaze*.py tests/test_paired*.py tests/test_wallpair*.py tests/test_mazecursor*.py tests/test_salience*.py
play:
	cd "$(DEV)" && $(GPU) boardqueries.py $(SOURCE)
eval:
	cd "$(DEV)" && $(GPU) longmentor.py eval $(MODEL) --ticks 36000 48000 60000
scores:
	cd "$(DEV)" && $(CPU) boardqueries_scores.py $(COMPARE)
verify:
	cd "$(DEV)" && $(CPU) boardqueries_verify.py $(SOURCE)
replay:
	cd "$(DEV)" && $(GPU) longmentor_replay.py $(MODEL) --double-queries
media:
	cd "$(DEV)" && $(CPU) boardqueries_media.py $(COMPARE)
run:
	$(MAKE) play
	$(MAKE) replay
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) verify
	$(MAKE) media
