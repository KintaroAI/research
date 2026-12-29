# Task 00501. Frozen paired cursor vision and six stored-memory policies.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
VISION ?= $(DATA)/exp_00451
OUT ?= $(DATA)/exp_00486
PYTHON ?= ./venv/bin/python
THREADS ?= 4
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=$(THREADS) MKL_NUM_THREADS=$(THREADS) OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
ARGS = --out "$(abspath $(OUT))" --vision "$(abspath $(VISION))"
.PHONY: test preflight eval verify media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_cursor_memory.py tests/test_pairedvision*.py tests/test_pairadapt*.py tests/test_mazecursor*.py
preflight:
	cd "$(DEV)" && $(CPU) cursor_memory.py preflight $(ARGS)
	cd "$(DEV)" && $(CPU) cursor_memory_verify.py preflight $(ARGS)
eval:
	cd "$(DEV)" && $(CPU) cursor_memory.py eval $(ARGS)
verify:
	cd "$(DEV)" && $(CPU) cursor_memory_verify.py verify $(ARGS)
media:
	cd "$(DEV)" && $(CPU) cursor_memory_media.py $(ARGS)
run:
	$(MAKE) eval
	$(MAKE) verify
	$(MAKE) media
