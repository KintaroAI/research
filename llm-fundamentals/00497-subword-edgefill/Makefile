PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00497/001_edgefill
ARGS = "$(OUT)" "$(DATA)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
export RAYON_NUM_THREADS := 1
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_edgefill.py
preflight run verify:
	$(if $(filter preflight,$@),CUDA_VISIBLE_DEVICES="" timeout 1800 $(PYTHON) -Bu ../dev/edgefill_panel.py $(ARGS))
	timeout 5700 $(PYTHON) -Bu ../dev/subword_edgefill.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 1800 $(PYTHON) -Bu ../dev/audit497.py $(ARGS)
