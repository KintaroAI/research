PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
CACHE ?= /tmp/loglm-4aJuAh/cache
OUT ?= $(DATA)/exp_00413/001_freshnames
ARGS = "$(OUT)" "$(DATA)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
export RAYON_NUM_THREADS := 1
export TOKENIZERS_PARALLELISM := false
.PHONY: test prepare qualify preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_freshnames.py
prepare:
	CUDA_VISIBLE_DEVICES="" timeout 1200 $(PYTHON) -Bu ../dev/freshnames_panel.py $(ARGS) "$(CACHE)"
qualify:
	CUDA_VISIBLE_DEVICES="" timeout 1200 $(PYTHON) -Bu ../dev/freshnames_check.py $(ARGS)
preflight run verify:
	timeout 1200 $(PYTHON) -Bu ../dev/subword_freshnames.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 1200 $(PYTHON) -Bu ../dev/audit413.py $(ARGS)
