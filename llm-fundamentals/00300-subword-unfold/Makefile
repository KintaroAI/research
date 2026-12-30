PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00300/001_unfold
F257 ?= $(DATA)/exp_00257/001_corpus
F263 ?= $(DATA)/exp_00263/001_recursive
F297 ?= $(DATA)/exp_00297/001_roleprobe
F285 ?= $(DATA)/exp_00285/001_handoff
ARGS = "$(OUT)" "$(F257)" "$(F263)" "$(F285)" "$(F297)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 1
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_unfold.py
preflight run verify:
	timeout 2400 $(PYTHON) -Bu ../dev/subword_unfold.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 2400 $(PYTHON) -B ../dev/audit300.py $(ARGS)
