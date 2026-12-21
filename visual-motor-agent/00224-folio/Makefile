# Task 00239. Independent fresh networks for character and page streams.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00224
VISION ?= $(DATA)/exp_00222
CORPUS ?= $(DATA)/exp_00219/src/input.txt
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CARDChar ?= 0
CARDPage ?= 1
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
ARGS = --out "$(abspath $(OUT))" --corpus "$(abspath $(CORPUS))"
BOTH = $(ARGS) --vision "$(abspath $(VISION))"
.PHONY: test parity optics optical-tables run score tables check media verify

test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_folio*.py tests/test_shared_vision.py tests/test_printed*.py

parity: parityChar parityPage
run: trainChar trainPage
optics: opticalChar opticalPage
score: scoreChar scorePage
verify: verifyChar verifyPage
parity%:
	cd ../dev && $(GPU) CUDA_VISIBLE_DEVICES=$(CARD$*) $(TORCH) -Bu folio_train.py $(BOTH) --arm $* $(if $(findstring parity,$@),--parity)

train%:
	cd ../dev && $(GPU) CUDA_VISIBLE_DEVICES=$(CARD$*) $(TORCH) -Bu folio_train.py $(BOTH) --arm $* $(if $(findstring parity,$@),--parity)

optical%:
	mkdir -p "$(abspath $(OUT))/$*"
	cd ../dev && $(GPU) CUDA_VISIBLE_DEVICES=$(CARD$*) $(TORCH) -Bu folio_eval.py $(BOTH) --arm $* $(if $(findstring verify,$@),--verify) $(if $(findstring optical,$@),--optical-only)

score%:
	mkdir -p "$(abspath $(OUT))/$*"
	cd ../dev && $(GPU) CUDA_VISIBLE_DEVICES=$(CARD$*) $(TORCH) -Bu folio_eval.py $(BOTH) --arm $* $(if $(findstring verify,$@),--verify) $(if $(findstring optical,$@),--optical-only)

verify%:
	mkdir -p "$(abspath $(OUT))/$*"
	cd ../dev && $(GPU) CUDA_VISIBLE_DEVICES=$(CARD$*) $(TORCH) -Bu folio_eval.py $(BOTH) --arm $* $(if $(findstring verify,$@),--verify) $(if $(findstring optical,$@),--optical-only)

optical-tables:
	cd ../dev && $(CPU) folio_eval.py $(ARGS) --tables --optical-only
	cd ../dev && $(CPU) folio_check.py $(BOTH) --optical-only

tables:
	cd ../dev && $(CPU) folio_eval.py $(ARGS) --tables

check:
	cd ../dev && $(CPU) folio_check.py $(BOTH)

media:
	cd ../dev && $(CPU) folio_media.py $(ARGS)
