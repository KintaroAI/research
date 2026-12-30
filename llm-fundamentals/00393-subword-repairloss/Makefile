PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00393/001_repairloss
F257 ?= $(DATA)/exp_00257/001_corpus
F348 ?= $(DATA)/exp_00348/001_gap
F357 ?= $(DATA)/exp_00357/001_bitdepth
F381 ?= $(DATA)/exp_00381/001_traverse
F387 ?= $(DATA)/exp_00387/001_sidecue
ARGS = "$(OUT)" "$(F257)" "$(F348)" "$(F357)" "$(F381)" "$(F387)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_repairloss.py
preflight run verify:
	timeout 5200 $(PYTHON) -Bu ../dev/subword_repairloss.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 900 $(PYTHON) -Bu ../dev/audit393.py $(ARGS)
