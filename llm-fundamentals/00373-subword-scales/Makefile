PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00373/001_scales
ARGS = "$(OUT)" "$(DATA)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_scales.py
preflight run verify:
	timeout 7200 $(PYTHON) -Bu ../dev/subword_scales.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 7200 $(PYTHON) -B ../dev/audit373.py $(ARGS)
