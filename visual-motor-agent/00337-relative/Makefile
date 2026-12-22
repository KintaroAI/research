# Task 00352. Fresh output directory per horizon.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00337
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
PARENT ?= $(DATA)/exp_00290
CAL ?= $(DATA)/exp_00300
START ?= $(DATA)/exp_00317
CARD ?= 1
WORKERS ?= 32
SCORE_WORKERS ?= 8
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
MODEL = $(DEST) --vision "$(abspath $(VISION))" --discs "$(abspath $(DISCS))"
LETTER ?= $(DATA)/exp_00318
PRIOR ?= $(DATA)/exp_00309
FOUR ?= $(DATA)/exp_00325
THREE ?= $(DATA)/exp_00326
PREVIOUS ?= $(DATA)/exp_00327
BUFFER ?= $(DATA)/exp_00328
SPLIT ?= $(DATA)/exp_00329
DEV ?= ../dev
END ?= 48000
ARMS = Full Cede
SOURCE = $(MODEL) --letter "$(abspath $(LETTER))"
STATE = $(MODEL) --three "$(abspath $(THREE))" --four "$(abspath $(FOUR))"
TICKS = 0 500 3000 6000 $(if $(filter 48000,$(END)),12000 24000 28000 32000 36000 40000 44000 48000)
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_relative*.py tests/test_cede*.py tests/test_radiusread*.py tests/test_interleave*.py tests/test_fresh*.py tests/test_twokeys*.py tests/test_buffer*.py tests/test_return_*.py tests/test_retire*.py tests/test_tolerance*.py tests/test_bound*.py tests/test_vacant*.py tests/test_synapse*.py tests/test_veto*.py tests/test_competition*.py tests/test_absence*.py tests/test_steady*.py tests/test_packed*.py tests/test_writer*.py
FRESH ?= $(DATA)/exp_00332
COURT ?= $(DATA)/exp_00319
VETO ?= $(DATA)/exp_00320
HISTORY = --previous "$(abspath $(PREVIOUS))" --court "$(abspath $(COURT))"
BANK = --fresh "$(abspath $(FRESH))" --parent "$(abspath $(PARENT))" --cal "$(abspath $(CAL))" --veto "$(abspath $(VETO))"
INTERLEAVE ?= $(DATA)/exp_00333
BOUND ?= $(DATA)/exp_00323
CEDE ?= $(DATA)/exp_00336
RECORD = --cede "$(abspath $(CEDE))"
.PHONY: test audit route train eval check media run
audit:
	cd "$(DEV)" && $(CPU) relative_audit.py $(DEST) --fresh "$(abspath $(FRESH))" --interleave "$(abspath $(INTERLEAVE))" --parent "$(abspath $(PARENT))" --letter "$(abspath $(LETTER))" --start "$(abspath $(START))" --bound "$(abspath $(BOUND))" --cal "$(abspath $(CAL))"
route:
	cd "$(DEV)" && $(CPU) relative_route.py $(RECORD) $(DEST) $(BANK) --arms $(ARMS) --end $(END)
train:
	cd "$(DEV)" && $(GPU) cede_train.py $(MODEL) --fresh "$(abspath $(FRESH))" --arms $(ARMS) --end $(END)
eval:
	cd "$(DEV)" && $(GPU) cede_eval.py $(SOURCE) --arms $(ARMS) --ticks $(TICKS) --workers $(SCORE_WORKERS)
check:
	cd "$(DEV)" && $(GPU) relative_check.py $(RECORD) $(SOURCE) $(HISTORY) $(BANK) --arms $(ARMS) --replay --workers $(SCORE_WORKERS)
media:
	cd "$(DEV)" && $(CPU) relative_media.py $(RECORD) $(DEST) --fresh "$(abspath $(FRESH))" --discs "$(abspath $(DISCS))" --previous "$(abspath $(PREVIOUS))" --arms $(ARMS) --ticks $(TICKS)
run:
	$(MAKE) audit
	$(MAKE) route
	$(MAKE) train
	$(MAKE) eval
	$(MAKE) check
	$(MAKE) media
