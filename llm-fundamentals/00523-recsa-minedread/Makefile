PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
CACHE ?= /tmp/tinystories-f146
OUT ?= $(DATA)/exp_00523/001_minedread
F257 ?= $(DATA)/exp_00257/001_corpus
F258 ?= $(DATA)/exp_00258/001_dense
F431 ?= $(DATA)/exp_00431/001_distance
F435 ?= $(DATA)/exp_00435/001_length
F441 ?= $(DATA)/exp_00441/001_locate
F444 ?= $(DATA)/exp_00444/001_index
F506 ?= $(DATA)/exp_00506/001_aging
F228 ?= $(DATA)/exp_00228/001_scatter
F242 ?= $(DATA)/exp_00242/001_transfer
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1,0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
F452 ?= $(DATA)/exp_00452/001_unseen
F511 ?= $(DATA)/exp_00511/001_fixedage
F514 ?= $(DATA)/exp_00514/001_confirmage
F516 ?= $(DATA)/exp_00516/001_transferage
F520 ?= $(DATA)/exp_00520/001_mining
INPUTS = "$(OUT)" "$(F257)" "$(CACHE)" "$(F228)" "$(F242)" "$(F258)" "$(F431)" "$(F435)" "$(F441)" "$(F444)" "$(F506)" "$(F452)" "$(F511)" "$(F514)" "$(F516)" "$(F520)"
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_recsa_minedread.py
preflight run verify:
	timeout 10800 $(PYTHON) -Bu ../dev/recsa_minedread.py $@ $(INPUTS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/audit523.py $(INPUTS)
