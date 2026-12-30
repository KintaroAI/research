PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00360/001_longrecall
CACHE ?= /tmp/loglm-4aJuAh/cache
ARGS = "$(OUT)" "$(DATA)" "$(CACHE)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
export TOKENIZERS_PARALLELISM := false
export RAYON_NUM_THREADS := 1
.PHONY: test prepare preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_longrecall.py
prepare:
	CUDA_VISIBLE_DEVICES="" timeout 1800 $(PYTHON) -Bu ../dev/longrecall_panel.py $(ARGS)
preflight run verify:
	timeout 1800 $(PYTHON) -Bu ../dev/subword_longrecall.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 1800 $(PYTHON) -B ../dev/audit360.py $(ARGS)
