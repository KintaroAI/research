PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00349/001_votes
ARGS = "$(OUT)" "$(DATA)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0,1
export OPENBLAS_NUM_THREADS := 4
export MKL_NUM_THREADS := 2
export OMP_NUM_THREADS := 2
export RAYON_NUM_THREADS := 1
export TOKENIZERS_PARALLELISM := false
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_votes.py
preflight run verify:
	timeout 3600 $(PYTHON) -Bu ../dev/subword_votes.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 3600 $(PYTHON) -Bu ../dev/audit349.py $(ARGS)
