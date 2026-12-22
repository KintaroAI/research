# Task 00313. Run in an empty OUT.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00298
VISION ?= $(DATA)/exp_00222
PARENT ?= $(DATA)/exp_00290
FULL ?= $(DATA)/exp_00291
PRIOR ?= $(DATA)/exp_00297
WORKERS ?= 8
PYTHON ?= ./venv/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
DEST = --out "$(abspath $(OUT))"
SOURCE = $(DEST) --vision "$(abspath $(VISION))" --parent "$(abspath $(PARENT))" --full "$(abspath $(FULL))"
MOVIES = --prior "$(abspath $(PRIOR))"

.PHONY: test inputs route scores check media run
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_radius_*.py tests/test_transition_inputs.py tests/test_handoff_*.py tests/test_writer_train.py tests/test_shared_vision.py
inputs:
	cd ../dev && $(CPU) radius_inputs.py $(SOURCE) --workers $(WORKERS)
route:
	cd ../dev && $(CPU) radius_run.py $(DEST) --full "$(abspath $(FULL))" $(MOVIES)
scores:
	cd ../dev && $(CPU) radius_scores.py $(DEST) $(MOVIES)
check:
	cd ../dev && $(CPU) radius_check.py $(SOURCE) $(MOVIES)
media:
	cd ../dev && $(CPU) radius_media.py $(DEST) $(MOVIES)
run:
	$(MAKE) inputs
	$(MAKE) route
	$(MAKE) scores
	$(MAKE) check
	$(MAKE) media
