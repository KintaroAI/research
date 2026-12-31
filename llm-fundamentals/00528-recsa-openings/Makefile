PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
CACHE ?= /tmp/tinystories-f146
OUT ?= $(DATA)/exp_00528/001_openings
F257 ?= $(DATA)/exp_00257/001_corpus
F228 ?= $(DATA)/exp_00228/001_scatter
F242 ?= $(DATA)/exp_00242/001_transfer
F441 ?= $(DATA)/exp_00441/001_locate
F452 ?= $(DATA)/exp_00452/001_unseen
F514 ?= $(DATA)/exp_00514/001_confirmage
F520 ?= $(DATA)/exp_00520/001_mining
F522 ?= $(DATA)/exp_00522/001_rerank
F526 ?= $(DATA)/exp_00526/001_keyprior
F435 ?= $(DATA)/exp_00435/001_length
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
INPUTS = "$(OUT)" "$(F257)" "$(CACHE)" "$(F228)" "$(F242)" "$(F441)" "$(F452)" "$(F514)" "$(F520)" "$(F522)" "$(F526)" "$(F435)" "$(DATA)"
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_recsa_openings.py
preflight run verify:
	timeout 3600 $(PYTHON) -Bu ../dev/recsa_openings.py $@ $(INPUTS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/audit528.py $(INPUTS)
