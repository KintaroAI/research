PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00355/001_hidden
ARGS = "$(OUT)" "$(DATA)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 4
export MKL_NUM_THREADS := 2
export OMP_NUM_THREADS := 2
export RAYON_NUM_THREADS := 1
export TOKENIZERS_PARALLELISM := false
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_hidden.py
preflight run verify:
	timeout 2400 $(PYTHON) -Bu ../dev/subword_hidden.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 2400 $(PYTHON) -Bu ../dev/audit355.py $(ARGS)
