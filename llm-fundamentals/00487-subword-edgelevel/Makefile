PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
CACHE ?= /tmp/loglm-4aJuAh/cache
OUT ?= $(DATA)/exp_00487/001_edgelevel
ARGS = "$(OUT)" "$(DATA)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
export RAYON_NUM_THREADS := 1
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_edgelevel.py
preflight run verify:
	$(if $(filter preflight,$@),CUDA_VISIBLE_DEVICES="" timeout 5700 $(PYTHON) -Bu ../dev/edgelevel_panel.py $(ARGS) "$(CACHE)")
	timeout 5700 $(PYTHON) -Bu ../dev/subword_edgelevel.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 5700 $(PYTHON) -Bu ../dev/audit487.py $(ARGS) "$(CACHE)"
