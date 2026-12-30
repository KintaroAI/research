PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00271/001_roles
F257 ?= $(DATA)/exp_00257/001_corpus
F259 ?= $(DATA)/exp_00259/001_slots
F265 ?= $(DATA)/exp_00265/001_consequence
CACHE ?= /tmp/tinystories-f146
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
export TOKENIZERS_PARALLELISM := true
export RAYON_NUM_THREADS := 3
INPUTS = "$(OUT)" "$(F257)" "$(F259)" "$(F265)" "$(CACHE)"
.PHONY: test preflight run verify audit
test:
	F257_CORPUS="$(F257)" F146_CACHE="$(CACHE)" CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_roles.py
preflight run verify:
	timeout 1500 $(PYTHON) -Bu ../dev/subword_roles.py $@ $(INPUTS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/audit271.py $(INPUTS)
