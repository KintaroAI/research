PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00388/001_transferread
ARGS = "$(OUT)" "$(DATA)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_transferread.py
preflight run verify:
	timeout 5400 $(PYTHON) -Bu ../dev/subword_transferread.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 5400 $(PYTHON) -B ../dev/audit388.py $(ARGS)
