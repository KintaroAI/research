PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
CACHE ?= /tmp/loglm-4aJuAh/cache
OUT ?= $(DATA)/exp_00466/001_keypairs
ARGS = "$(OUT)" "$(DATA)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
export RAYON_NUM_THREADS := 1
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_keypairs.py
preflight run verify:
	$(if $(filter preflight,$@),CUDA_VISIBLE_DEVICES="" timeout 1800 $(PYTHON) -Bu ../dev/keypairs_panel.py $(ARGS) "$(CACHE)")
	timeout 1800 $(PYTHON) -Bu ../dev/subword_keypairs.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 1800 $(PYTHON) -Bu ../dev/audit466.py $(ARGS) "$(CACHE)"
