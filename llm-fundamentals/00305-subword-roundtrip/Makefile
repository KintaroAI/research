PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00305/001_roundtrip
F257 ?= $(DATA)/exp_00257/001_corpus
F263 ?= $(DATA)/exp_00263/001_recursive
F280 ?= $(DATA)/exp_00280/001_trits
F285 ?= $(DATA)/exp_00285/001_handoff
F289 ?= $(DATA)/exp_00289/001_preserve
F296 ?= $(DATA)/exp_00296/001_prevention
F298 ?= $(DATA)/exp_00298/001_edges
ARGS = "$(OUT)" "$(F257)" "$(F263)" "$(F280)" "$(F285)" "$(F289)" "$(F296)" "$(F298)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 1
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_roundtrip.py
preflight run verify:
	timeout 1800 $(PYTHON) -Bu ../dev/subword_roundtrip.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 1800 $(PYTHON) -B ../dev/audit305.py $(ARGS)
